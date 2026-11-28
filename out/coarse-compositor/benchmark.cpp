#include "benchmark_common.hpp"

#include <svo/Renderer.hpp>

#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <iomanip>

namespace {

constexpr int kSide = 512;
constexpr int kSamples = 17;
constexpr int kLaunches = 8;
constexpr std::array kResolutions{16, 32, 64};

struct Workload {
  svo::Octree tree;
  svo::RayBatch rays;
  std::vector<float> sigma;
  std::vector<float> color;
};

struct Errors {
  float rgb = 0.0f;
  float opacity = 0.0f;
  float depth = 0.0f;
  std::size_t hits = 0;
  std::size_t miss_mismatches = 0;
};

std::vector<float> payload(const svo::SerializedScene& scene, std::string_view name) {
  for (const auto& array : scene.arrays) {
    if (array.name == name && array.dtype == svo::SerializedArrayDType::Float32 &&
        array.data.size() % sizeof(float) == 0) {
      std::vector<float> values(array.data.size() / sizeof(float));
      std::memcpy(values.data(), array.data.data(), array.data.size());
      return values;
    }
  }
  throw std::runtime_error("missing float32 scene payload");
}

Workload lego(const char* scene_path, const char* camera_path) {
  const auto scene = svo::load_svo(scene_path);
  std::ifstream camera_file(camera_path);
  float angle = 0;
  std::array<std::array<float, 4>, 4> matrix{};
  camera_file >> angle;
  for (auto& row : matrix) {
    for (auto& value : row) {
      camera_file >> value;
    }
  }
  if (!camera_file) {
    throw std::runtime_error("could not read Lego camera");
  }
  const glm::vec3 origin{matrix[0][3], matrix[1][3], matrix[2][3]};
  const glm::vec3 forward{-matrix[0][2], -matrix[1][2], -matrix[2][2]};
  const glm::vec3 up{matrix[0][1], matrix[1][1], matrix[2][1]};
  // Restrict rays to the central 60% of the source camera's field of view.
  const float focal = (0.5f * kSide / 0.60f) / std::tan(0.5f * angle);
  const auto camera = svo::Camera::from_intrinsics(
      origin, origin + forward, up, {kSide, kSide, focal, focal, kSide * 0.5f, kSide * 0.5f});
  return {scene.tree, svo::generate_rays_cpu(camera), payload(scene, "sigma"), payload(scene, "color")};
}

Workload synthetic(std::string_view name) {
  svo::BuildOptions build;
  const bool dense = name == "dense";
  const bool shell = name == "shell";
  build.max_depth = dense ? 6 : (shell ? 7 : 8);
  const int size = 1 << build.max_depth;
  std::vector<glm::ivec3> coordinates;
  if (dense || shell) {
    for (int z = 0; z < size; ++z) {
      for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
          const glm::vec3 offset = glm::vec3{x, y, z} + 0.5f - 0.5f * size;
          const float radius_squared = glm::dot(offset, offset);
          if (dense || (radius_squared >= 48.0f * 48.0f && radius_squared < 51.0f * 51.0f)) {
            coordinates.emplace_back(x, y, z);
          }
        }
      }
    }
  } else {
    std::mt19937 rng(433);
    std::uniform_int_distribution<int> position(0, size - 1);
    for (int i = 0; i < 8192; ++i) {
      const int x = position(rng);
      const int y = position(rng);
      const int z = position(rng);
      coordinates.emplace_back(x, y, z);
    }
  }

  Workload workload;
  workload.tree = svo::Octree::from_voxels_cpu(coordinates, build);
  svo_bench::make_payloads(workload.tree, workload.sigma, workload.color);
  for (int row = 0; row < kSide; ++row) {
    for (int column = 0; column < kSide; ++column) {
      const float extent = shell ? 0.47f : 0.78f;
      const float y = 0.5f + extent * ((column + 0.5f) / kSide - 0.5f);
      const float z = 0.5f + extent * ((row + 0.5f) / kSide - 0.5f);
      workload.rays.origins.emplace_back(-1.0f, y, z);
      workload.rays.directions.emplace_back(1.0f, 0.05f, -0.025f);
    }
  }
  return workload;
}

Errors compare(const svo::RenderBatch& actual, const svo::RenderBatch& direct) {
  Errors errors;
  for (std::size_t i = 0; i < direct.depth.size(); ++i) {
    for (int channel = 0; channel < 3; ++channel) {
      errors.rgb = std::max(errors.rgb, std::abs(actual.rgb[i][channel] - direct.rgb[i][channel]));
    }
    errors.opacity = std::max(errors.opacity, std::abs(actual.opacity[i] - direct.opacity[i]));
    const bool hit = std::isfinite(direct.depth[i]);
    errors.hits += hit;
    if (hit && std::isfinite(actual.depth[i])) {
      errors.depth = std::max(errors.depth, std::abs(actual.depth[i] - direct.depth[i]));
    } else if (actual.depth[i] != direct.depth[i]) {
      ++errors.miss_mismatches;
    }
    if (!std::isfinite(actual.rgb[i].x) || !std::isfinite(actual.rgb[i].y) ||
        !std::isfinite(actual.rgb[i].z) || !std::isfinite(actual.opacity[i])) {
      throw std::runtime_error("render produced nonfinite RGB or opacity");
    }
  }
  return errors;
}

void benchmark(std::string_view name, const Workload& workload, std::ostream& raw, std::ostream& metadata) {
  const auto& tree = workload.tree;
  if (tree.branching() != svo::BranchingMode::Octree8) {
    throw std::runtime_error("the experiment requires an Octree8 scene");
  }
  svo_bench::CudaStream cuda_stream;
  const auto stream = cuda_stream.get();
  const auto count = workload.rays.origins.size();
  const auto nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(tree.nodes(), svo::Device::CUDA, stream);
  const auto leaf_payload = svo::DeviceBuffer<std::uint32_t>::from_host(
      tree.leaf_payload_indices(), svo::Device::CUDA, stream);
  const auto origins = svo::DeviceBuffer<glm::vec3>::from_host(workload.rays.origins, svo::Device::CUDA, stream);
  const auto directions = svo::DeviceBuffer<glm::vec3>::from_host(workload.rays.directions, svo::Device::CUDA, stream);
  const auto sigma = svo::DeviceBuffer<float>::from_host(workload.sigma, svo::Device::CUDA, stream);
  const auto color = svo::DeviceBuffer<float>::from_host(workload.color, svo::Device::CUDA, stream);
  svo::DeviceBuffer<glm::vec3> rgb(count, svo::Device::CUDA);
  svo::DeviceBuffer<float> depth(count, svo::Device::CUDA);
  svo::DeviceBuffer<float> opacity(count, svo::Device::CUDA);
  svo::DeviceBuffer<svo::TraversalStats> stats(1, svo::Device::CUDA);
  svo::RenderOptions options;
  options.background_color = {0.22f, 0.3f, 0.42f};
  auto launch = [&](bool spans, const svo::CoarseOccupancyDeviceView* view, svo::TraversalStats* profile = nullptr) {
    options.coarse_occupancy = view;
    options.stats = profile;
    const auto renderer = spans ? svo::render_volume_macro_spans_cuda : svo::render_volume_cuda;
    renderer(nodes.data(), nodes.size(), leaf_payload.data(), leaf_payload.size(), tree.max_depth(),
             tree.root_bounds(), origins.data(), directions.data(), sigma.data(), color.data(), rgb.data(),
             depth.data(), opacity.data(), count, sigma.size(), options, stream);
  };
  auto read = [&] { return svo::RenderBatch{rgb.to_host(stream), depth.to_host(stream), opacity.to_host(stream)}; };

  launch(false, nullptr);
  const auto direct = read();
  for (const int resolution : kResolutions) {
    svo::CoarseOccupancyGrid grid;
    svo::DeviceCoarseOccupancyGrid device_grid;
    const auto cells = static_cast<std::size_t>(resolution) * resolution * resolution;
    svo::DeviceBuffer<std::uint32_t> copy_target(cells / 32, svo::Device::CUDA);
    for (int sample = 0; sample < 5; ++sample) {
      const double grid_cpu_ms = svo_bench::time_wall_ms([&] {
        grid = svo::CoarseOccupancyGrid::from_octree(tree, resolution);
      });
      const double upload_wall_ms = svo_bench::time_wall_ms([&] {
        device_grid = svo::DeviceCoarseOccupancyGrid(grid, stream);
        svo_bench::check(cudaStreamSynchronize(stream), "grid upload sync");
      });
      const float copy_gpu_ms = svo_bench::time_cuda_ms(stream, [&] {
        svo_bench::check(cudaMemcpyAsync(copy_target.data(), grid.words().data(),
            grid.size_bytes(), cudaMemcpyHostToDevice, stream), "grid copy");
      });
      std::size_t filled = 0;
      for (const auto word : grid.words()) {
        filled += std::popcount(word);
      }
      metadata << "{\"scene\":\"" << name << "\",\"resolution\":" << resolution << ",\"setup_sample\":" << sample
               << ",\"grid_bytes\":" << grid.size_bytes() << ",\"filled_cells\":" << filled << ",\"grid_cpu_ms\":"
               << grid_cpu_ms << ",\"upload_wall_ms\":" << upload_wall_ms << ",\"copy_gpu_ms\":" << copy_gpu_ms << "}\n";
    }
    const auto view = device_grid.view();
    const std::array methods{"direct", "gate", "spans"};
    auto render_method = [&](int method, svo::TraversalStats* profile = nullptr) {
      launch(method == 2, method == 0 ? nullptr : &view, profile);
    };
    for (int method = 0; method < 3; ++method) {
      render_method(method);
      const Errors errors = compare(read(), direct);
      svo_bench::check(cudaMemsetAsync(stats.data(), 0, sizeof(svo::TraversalStats), stream), "profile clear");
      render_method(method, stats.data());
      const auto profile = stats.to_host(stream)[0];
      metadata << "{\"scene\":\"" << name << "\",\"resolution\":" << resolution << ",\"method\":\""
               << methods[method] << "\",\"rays\":" << count << ",\"leaves\":" << tree.num_leaves()
               << ",\"hits\":" << errors.hits << ",\"rgb_max_abs\":" << errors.rgb
               << ",\"depth_max_abs\":" << errors.depth << ",\"opacity_max_abs\":" << errors.opacity
               << ",\"miss_mismatches\":" << errors.miss_mismatches << ",\"nodes_visited\":" << profile.nodes_visited
               << ",\"leaf_segments\":" << profile.leaf_segments << ",\"early_terminations\":" << profile.early_terminations
               << ",\"macro_tested\":" << profile.macro_cells_tested << ",\"macro_skipped\":" << profile.macro_cells_skipped
               << ",\"macro_tree_entries\":" << profile.macro_tree_entries << "}\n";
      if (method == 2 && (errors.rgb > 3.0e-5f || errors.depth > 3.0e-5f ||
                          errors.opacity > 3.0e-5f || errors.miss_mismatches > 0)) {
        metadata.flush();
        throw std::runtime_error("macro span render parity failed");
      }
    }
    for (int warm = 0; warm < 4; ++warm) {
      for (int method = 0; method < 3; ++method) {
        render_method(method);
      }
    }
    svo_bench::check(cudaStreamSynchronize(stream), "warmup sync");
    for (int sample = 0; sample < kSamples; ++sample) {
      for (int order = 0; order < 3; ++order) {
        const int method = (order + sample) % 3;
        const float elapsed = svo_bench::time_cuda_ms(stream, [&] {
          for (int repeat = 0; repeat < kLaunches; ++repeat) {
            render_method(method);
          }
        });
        raw << name << ',' << resolution << ',' << sample << ',' << order << ',' << methods[method] << ','
            << kLaunches << ',' << count << ',' << elapsed << '\n';
      }
    }
    raw.flush();
    metadata.flush();
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: benchmark scene.svo camera.txt timings.csv metadata.jsonl\n";
    return 2;
  }
  try {
    std::ofstream raw(argv[3]);
    std::ofstream metadata(argv[4]);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    metadata.exceptions(std::ios::badbit | std::ios::failbit);
    metadata << std::setprecision(9) << "{\"gpu\":\"" << svo_bench::gpu_name() << "\"}\n";
    raw << std::setprecision(9) << "scene,resolution,sample,order,method,launches,rays,elapsed_gpu_ms\n";
    benchmark("lego", lego(argv[1], argv[2]), raw, metadata);
    for (const std::string_view name : {"shell", "scattered", "dense"}) {
      benchmark(name, synthetic(name), raw, metadata);
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
