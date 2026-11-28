#include <svo/Error.hpp>
#include <svo/Octree.hpp>
#include <svo/Serialization.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kSeed = 20260712u;
constexpr std::size_t kMillion = 1'000'000;
constexpr std::size_t kPayloadRows = 23 + 512;
constexpr char kConflictMessage[] = "duplicate voxel coordinates must have matching payload indices";

enum class Shape { Dense, Sparse, IdenticalHigh, IdenticalZero, Corner };
enum class Payload { Identity, Remapped, Conflict };

struct Case {
  std::string_view name;
  Shape shape;
  int depth;
  std::size_t input_count;
  int dense_side = 0;
  Payload payload = Payload::Identity;
};

constexpr Case kCases[]{
    {"dense_d2", Shape::Dense, 2, 64, 4},
    {"dense_d5", Shape::Dense, 5, 32'768, 32},
    {"dense_d6", Shape::Dense, 6, 262'144, 64},
    {"dense_d22_split", Shape::Dense, 22, 32'768, 32, Payload::Remapped},
    {"sparse_d8", Shape::Sparse, 8, 65'536},
    {"sparse_d21", Shape::Sparse, 21, 65'536},
    {"sparse_d22", Shape::Sparse, 22, 65'536, 0, Payload::Remapped},
    {"sparse_d30", Shape::Sparse, 30, 65'536},
    {"identical_d30_high", Shape::IdenticalHigh, 30, kMillion},
    {"identical_d30_zero", Shape::IdenticalZero, 30, kMillion},
    {"corner_d30_equal", Shape::Corner, 30, kMillion, 0, Payload::Remapped},
    {"corner_d30_conflict", Shape::Corner, 30, kMillion, 0, Payload::Conflict},
};

struct Input {
  std::vector<glm::ivec3> coordinates;
  std::vector<std::uint32_t> payload_indices;
  std::vector<svo::SerializedArray> arrays;
};

Input make_input(const Case& workload) {
  Input input;
  auto& coordinates = input.coordinates;
  coordinates.reserve(workload.input_count);
  const int limit = 1 << workload.depth;
  std::mt19937 random{kSeed};
  const auto sample = [&random](int mask) { return static_cast<int>(random() & mask); };

  switch (workload.shape) {
    case Shape::Dense: {
      const int offset = (limit - workload.dense_side) / 2;
      for (int z = 0; z < workload.dense_side; ++z) {
        for (int y = 0; y < workload.dense_side; ++y) {
          for (int x = 0; x < workload.dense_side; ++x) {
            coordinates.emplace_back(offset + x, offset + y, offset + z);
          }
        }
      }
      std::shuffle(coordinates.begin(), coordinates.end(), random);
      break;
    }
    case Shape::Sparse:
      for (std::size_t index = 0; index < workload.input_count; ++index) {
        coordinates.push_back({sample(limit - 1), sample(limit - 1), sample(limit - 1)});
      }
      coordinates[0] = glm::ivec3{0};
      coordinates[1] = glm::ivec3{limit - 1};
      break;
    case Shape::IdenticalHigh:
      coordinates.assign(workload.input_count, glm::ivec3{limit - 1});
      break;
    case Shape::IdenticalZero:
      coordinates.assign(workload.input_count, glm::ivec3{0});
      break;
    case Shape::Corner:
      for (std::size_t index = 0; index < workload.input_count; ++index) {
        const int offset = limit - 8;
        coordinates.push_back({offset + sample(7), offset + sample(7), offset + sample(7)});
      }
      coordinates.back() = coordinates.front();
      break;
  }

  if (workload.payload != Payload::Identity) {
    auto& indices = input.payload_indices;
    indices.reserve(coordinates.size());
    for (const glm::ivec3& coordinate : coordinates) {
      const int local_row = (coordinate.x & 7) | ((coordinate.y & 7) << 3) | ((coordinate.z & 7) << 6);
      indices.push_back(23u + static_cast<std::uint32_t>(local_row));
    }
    if (workload.payload == Payload::Conflict) {
      indices.back() = 0;
    }

    std::vector<float> values(kPayloadRows);
    for (std::size_t row = 0; row < values.size(); ++row) {
      values[row] = static_cast<float>(row) * 0.25f;
    }
    std::vector<std::byte> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    input.arrays.push_back(
        {"remapped_values", svo::SerializedArrayDType::Float32, {kPayloadRows, 1}, std::move(bytes)});
  }
  return input;
}

std::optional<svo::Octree> build(const Case& workload, const Input& input) {
  svo::BuildOptions options;
  options.max_depth = workload.depth;
  try {
    auto tree = workload.payload == Payload::Identity
        ? svo::Octree::from_voxels_cpu(input.coordinates, options)
        : svo::Octree::from_voxels_cpu(input.coordinates, input.payload_indices, options);
    if (workload.payload == Payload::Conflict) {
      throw std::runtime_error("conflicting duplicate payload indices were accepted");
    }
    return tree;
  } catch (const svo::ValidationError& error) {
    if (workload.payload != Payload::Conflict || error.what() != std::string_view{kConflictMessage}) {
      throw;
    }
    return std::nullopt;
  }
}

void benchmark(const Case& workload, const std::string& path) {
  using Clock = std::chrono::steady_clock;
  using Nanoseconds = std::chrono::nanoseconds;

  Input input = make_input(workload);
  (void)build(workload, input);  // One untimed warmup with the same input.
  const auto build_start = Clock::now();
  auto tree = build(workload, input);
  const auto build_ns = std::chrono::duration_cast<Nanoseconds>(Clock::now() - build_start).count();

  std::cout << workload.depth << ',' << input.coordinates.size() << ',';
  if (!tree) {
    std::cout << "conflict,,," << build_ns << ",\n";
    return;
  }

  const auto nodes = tree->num_nodes();
  const auto leaves = tree->num_leaves();
  svo::SerializedScene scene{std::move(*tree), std::move(input.arrays)};
  const auto save_start = Clock::now();
  svo::save_svo(path, scene);
  const auto save_ns = std::chrono::duration_cast<Nanoseconds>(Clock::now() - save_start).count();
  std::cout << "ok," << nodes << ',' << leaves << ',' << build_ns << ',' << save_ns << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--list") {
    for (const Case& workload : kCases) {
      std::cout << workload.name << '\n';
    }
    return 0;
  }
  if (argc != 3) {
    std::cerr << "usage: morton_benchmark --list | CASE OUTPUT.svo\n";
    return 1;
  }

  for (const Case& workload : kCases) {
    if (workload.name == argv[1]) {
      try {
        benchmark(workload, argv[2]);
        return 0;
      } catch (const std::exception& error) {
        std::cerr << workload.name << ": " << error.what() << '\n';
        return 1;
      }
    }
  }
  std::cerr << "unknown benchmark case: " << argv[1] << '\n';
  return 1;
}
