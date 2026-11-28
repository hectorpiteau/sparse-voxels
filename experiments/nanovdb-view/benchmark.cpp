#include "NanoVdbView.hpp"

#include <svo/DeviceBuffer.hpp>
#include <svo/Query.hpp>
#include <svo/Serialization.hpp>

#if SVO_ENABLE_CUDA
#include "benchmark_common.hpp"

void evict_gpu_cache(std::uint32_t* buffer, std::size_t count, cudaStream_t stream);
#endif

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace {

using svo::experimental::NanoVdbView;
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kSeed = 20261128;
constexpr std::size_t kQueries = 1 << 18;
constexpr int kLookupSamples = 12;
constexpr int kSetupSamples = 7;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

svo::Octree synthetic(bool clustered) {
  constexpr int cells = 40960;
  svo::BuildOptions options;
  options.max_depth = 8;
  options.root_bounds = {glm::vec3{-3, 2, -1}, glm::vec3{5, 6, 15}};
  std::mt19937 rng(kSeed);
  std::unordered_set<std::uint32_t> used;
  std::vector<glm::ivec3> coordinates;
  if (clustered) {
    // 80 distinct full 8^3 blocks, sampled over the same domain as the dispersed case.
    while (coordinates.size() < cells) {
      const auto block = static_cast<std::uint32_t>(rng()) & 0x7fffu;
      if (!used.insert(block).second) continue;
      const glm::ivec3 origin{(block & 31u) * 8, ((block >> 5) & 31u) * 8, (block >> 10) * 8};
      for (int z = 0; z < 8; ++z) {
        for (int y = 0; y < 8; ++y) {
          for (int x = 0; x < 8; ++x) coordinates.push_back(origin + glm::ivec3{x, y, z});
        }
      }
    }
  } else {
    while (coordinates.size() < cells) {
      const auto cell = static_cast<std::uint32_t>(rng()) & 0xffffffu;
      if (used.insert(cell).second) {
        coordinates.emplace_back(cell & 255u, (cell >> 8) & 255u, cell >> 16);
      }
    }
  }
  // Deliberately shuffled, shared rows. Time a payload-row lookup on both paths.
  std::vector<std::uint32_t> rows;
  for (std::size_t i = 0; i < coordinates.size(); ++i) rows.push_back(rng() % (cells / 2));
  return svo::Octree::from_voxels_cpu(coordinates, rows, options);
}

std::uint64_t morton(const glm::ivec3& coordinate, int depth) {
  std::uint64_t value = 0;
  for (int bit = 0; bit < depth; ++bit) {
    for (int axis = 0; axis < 3; ++axis) {
      value |= static_cast<std::uint64_t>((coordinate[axis] >> bit) & 1) << (3 * bit + axis);
    }
  }
  return value;
}

struct QuerySample {
  std::uint64_t order;
  glm::vec3 point;
};

std::vector<QuerySample> make_batch(const svo::Octree& tree) {
  const auto& specs = tree.leaf_specs();
  const int depth = tree.max_depth();
  const int resolution = 1 << depth;
  const auto& bounds = tree.root_bounds();
  const glm::vec3 step = (bounds[1] - bounds[0]) / static_cast<float>(resolution);
  std::mt19937 rng(kSeed);
  std::uniform_int_distribution<std::size_t> leaf(0, specs.size() - 1);
  std::vector<QuerySample> samples;
  samples.reserve(kQueries);
  for (std::size_t i = 0; i < kQueries; ++i) {
    glm::vec3 index;
    if (i < kQueries / 2) {
      const auto& spec = specs[leaf(rng)];
      index = glm::vec3(spec.coord_min) + glm::vec3(0.5f * (1 << (depth - spec.depth)));
    } else {
      const unsigned mask = resolution - 1;
      index = glm::vec3{rng() & mask, rng() & mask, rng() & mask} + glm::vec3(0.5f);
    }
    samples.push_back({morton(glm::ivec3(index), depth), bounds[0] + step * index});
  }
  return samples;
}

std::uint64_t digest(const std::vector<std::int32_t>& rows) {
  std::uint64_t result = 14695981039346656037ull;
  for (const auto row : rows) {
    result = (result ^ static_cast<std::uint32_t>(row)) * 1099511628211ull;
  }
  return result;
}

struct Csv {
  explicit Csv(const std::filesystem::path& out)
      : lookup(out / "lookup.csv"), setup(out / "setup.csv"), footprint(out / "footprint.csv") {
    for (auto* file : {&lookup, &setup, &footprint}) {
      file->exceptions(std::ios::badbit | std::ios::failbit);
      *file << std::fixed << std::setprecision(6);
    }
    lookup << "scene,device,order,cache,sample,queries,hits,row_digest,first,native_ms,nanovdb_ms\n";
    setup << "scene,sample,conversion_ms,native_upload_ms,nanovdb_upload_ms\n";
    footprint << "scene,leaves,grids,active_indices,native_resident_bytes,native_v1_topology_bytes,"
                 "nanovdb_grid_bytes,nanovdb_mapping_bytes,nanovdb_device_bytes\n";
  }

  void write_lookup(std::string_view scene, const char* device, const char* order, bool cold,
                    int sample, std::size_t hits, std::uint64_t checksum,
                    double native, double nano) {
    lookup << scene << ',' << device << ',' << order << ',' << (cold ? "cold_start" : "warm") << ','
           << sample << ',' << kQueries << ',' << hits << ',' << checksum << ','
           << (sample % 2 == 0 ? "native" : "nanovdb") << ',' << native << ',' << nano << '\n';
  }

  std::ofstream lookup;
  std::ofstream setup;
  std::ofstream footprint;
};

void verify(const std::vector<std::int32_t>& actual, const std::vector<std::int32_t>& expected) {
  if (actual != expected) throw std::runtime_error("exact result mismatch before benchmark");
}

class CpuCacheSweep {
 public:
  void run() const {
    const volatile auto* bytes = buffer_.data();
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < buffer_.size(); i += 64) sum += bytes[i];
    if (sum == 0) throw std::runtime_error("invalid CPU sweep");
  }

 private:
  const std::vector<std::uint8_t> buffer_ = std::vector<std::uint8_t>(128u << 20, 1);
};

#if SVO_ENABLE_CUDA
struct NativeDevice {
  explicit NativeDevice(const svo::Octree& tree)
      : nodes(svo::DeviceBuffer<svo::NodeDescriptor>::from_host(tree.nodes(), svo::Device::CUDA)),
        rows(svo::DeviceBuffer<std::uint32_t>::from_host(tree.leaf_payload_indices(), svo::Device::CUDA)) {}
  svo::DeviceBuffer<svo::NodeDescriptor> nodes;
  svo::DeviceBuffer<std::uint32_t> rows;
};
#endif

void run_scene(Csv& csv, std::string_view name, const svo::Octree& tree, const CpuCacheSweep& cpu_cache) {
  if (tree.leaf_specs().empty() || tree.max_depth() > 21 ||
      tree.branching() != svo::BranchingMode::Octree8) {
    throw std::runtime_error("benchmark requires nonempty Octree8 with specs and depth <= 21");
  }

  std::unique_ptr<NanoVdbView> nano;
#if SVO_ENABLE_CUDA
  auto native_gpu = std::unique_ptr<NativeDevice>();
  svo::experimental::NanoVdbCudaView nano_gpu;
#endif
  for (int sample = 0; sample < kSetupSamples; ++sample) {
    const auto start = Clock::now();
    nano = std::make_unique<NanoVdbView>(tree);
    const auto build_ms = elapsed_ms(start);
    csv.setup << name << ',' << sample << ',' << build_ms << ',';
#if SVO_ENABLE_CUDA
    auto time_native = [&] {
      const auto upload = Clock::now();
      native_gpu = std::make_unique<NativeDevice>(tree);
      return elapsed_ms(upload);
    };
    auto time_nano = [&] {
      const auto upload = Clock::now();
      nano_gpu = nano->upload_cuda();
      return elapsed_ms(upload);
    };
    // Release the previous sample outside allocation and copy timing.
    native_gpu.reset();
    nano_gpu = {};
    double native_ms;
    double nano_ms;
    if (sample % 2 == 0) {
      native_ms = time_native();
      nano_ms = time_nano();
    } else {
      nano_ms = time_nano();
      native_ms = time_native();
    }
    csv.setup << native_ms << ',' << nano_ms;
#else
    csv.setup << ',';
#endif
    csv.setup << '\n';
    if (sample + 1 != kSetupSamples) nano.reset();
  }

  const auto storage = nano->storage();
  const auto native_bytes = tree.nodes().size() * sizeof(svo::NodeDescriptor) +
      tree.leaf_payload_indices().size() * sizeof(std::uint32_t);
  const auto serialized_bytes = 88 + native_bytes + 20 * tree.leaf_specs().size();
  csv.footprint << name << ',' << tree.num_leaves() << ',' << storage.grids << ','
                << storage.active_voxels << ',' << native_bytes << ',' << serialized_bytes << ','
                << storage.grid_bytes << ',' << storage.mapping_bytes << ',';
#if SVO_ENABLE_CUDA
  csv.footprint << nano_gpu.device_bytes();
  svo_bench::CudaStream stream;
  svo::DeviceBuffer<std::uint32_t> gpu_cache((64u << 20) / sizeof(std::uint32_t), svo::Device::CUDA);
  svo_bench::check(cudaMemset(gpu_cache.data(), 0, 64u << 20), "initialize GPU cache sweep");
#endif
  csv.footprint << '\n';

  auto samples = make_batch(tree);
  std::sort(samples.begin(), samples.end(), [](const auto& left, const auto& right) {
    return left.order < right.order;
  });
  for (const bool local : {true, false}) {
    if (!local) {
      std::mt19937 shuffle(kSeed + 1);
      std::shuffle(samples.begin(), samples.end(), shuffle);
    }
    const char* order = local ? "morton" : "randomized";
    std::vector<glm::vec3> points;
    points.reserve(samples.size());
    for (const auto& sample : samples) points.push_back(sample.point);
    const auto expected = svo::query_payload_indices(tree, points);
    const auto expected_leaves = svo::query_points(tree, points);
    verify(nano->query(points, true), expected);
    verify(nano->query(points), expected_leaves);
    const auto hits = std::count_if(expected_leaves.begin(), expected_leaves.end(),
                                    [](const auto id) { return id != -1; });
    const auto checksum = digest(expected);

    const auto native_query = [&] { return svo::query_payload_indices(tree, points); };
    const auto nano_query = [&] { return nano->query(points, true); };
    for (const bool cold : {true, false}) {
      auto measure = [&](const auto& query) {
        if (cold) cpu_cache.run();
        else (void)query();
        const auto start = Clock::now();
        const auto result = query();
        const double ms = elapsed_ms(start);
        verify(result, expected);
        return ms;
      };
      for (int sample = 0; sample < kLookupSamples; ++sample) {
        double native_ms;
        double nano_ms;
        if (sample % 2 == 0) {
          native_ms = measure(native_query);
          nano_ms = measure(nano_query);
        } else {
          nano_ms = measure(nano_query);
          native_ms = measure(native_query);
        }
        csv.write_lookup(name, "cpu", order, cold, sample, hits, checksum, native_ms, nano_ms);
      }
    }

#if SVO_ENABLE_CUDA
    const auto device_points = svo::DeviceBuffer<glm::vec3>::from_host(points, svo::Device::CUDA);
    svo::DeviceBuffer<std::int32_t> result(points.size(), svo::Device::CUDA);
    const auto launch_native = [&](bool rows) {
      svo::query_points_cuda(native_gpu->nodes.data(), native_gpu->nodes.size(),
                             native_gpu->rows.data(), native_gpu->rows.size(), tree.max_depth(),
                             tree.root_bounds(), device_points.data(), result.data(), points.size(),
                             svo::QueryOptions{rows}, stream.get());
    };
    const auto launch_nano = [&](bool rows) {
      nano_gpu.query(device_points.data(), result.data(), points.size(), rows, stream.get());
    };
    for (const auto rows : {false, true}) {
      const auto& reference = rows ? expected : expected_leaves;
      launch_native(rows);
      svo_bench::check(cudaStreamSynchronize(stream.get()), "native verification synchronization");
      verify(result.to_host(), reference);
      launch_nano(rows);
      svo_bench::check(cudaStreamSynchronize(stream.get()), "NanoVDB verification synchronization");
      verify(result.to_host(), reference);
    }

    for (const bool cold : {true, false}) {
      auto measure = [&](const auto& launch) {
        if (cold) {
          evict_gpu_cache(gpu_cache.data(), gpu_cache.size(), stream.get());
          svo_bench::check(cudaGetLastError(), "launch GPU cache sweep");
        } else {
          launch(true);
        }
        return svo_bench::time_cuda_ms(stream.get(), [&] { launch(true); });
      };
      for (int sample = 0; sample < kLookupSamples; ++sample) {
        double native_ms;
        double nano_ms;
        if (sample % 2 == 0) {
          native_ms = measure(launch_native);
          nano_ms = measure(launch_nano);
        } else {
          nano_ms = measure(launch_nano);
          native_ms = measure(launch_native);
        }
        csv.write_lookup(name, "cuda", order, cold, sample, hits, checksum, native_ms, nano_ms);
      }
    }
#endif
  }
  std::cerr << "Benchmarked " << name << " (" << tree.num_leaves() << " leaves)\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("usage: svo_nanovdb_view_benchmark LEGO.svo RESULT_DIRECTORY");
    const std::filesystem::path directory(argv[2]);
    std::filesystem::create_directories(directory);
    Csv csv(directory);
    const CpuCacheSweep cpu_cache;
#if SVO_ENABLE_CUDA
    // Initialize the CUDA context outside setup timing.
    svo_bench::check(cudaFree(nullptr), "initialize CUDA context");
#endif
    run_scene(csv, "clustered", synthetic(true), cpu_cache);
    run_scene(csv, "dispersed", synthetic(false), cpu_cache);
    run_scene(csv, "lego", svo::load_svo(argv[1]).tree, cpu_cache);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
