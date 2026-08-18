#include "benchmark_common.hpp"

#include <svo/Builder.hpp>
#include <svo/VoxelRegularization.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Config {
  int leaf_depth = 5;
  int iterations = 20;
  std::size_t sample_count = 0;
  std::uint64_t seed = svo_bench::kDefaultSeed;
};

Config parse_config(int argc, char** argv) {
  Config config;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    if (index + 1 >= argc) {
      throw std::runtime_error(flag + " requires a value");
    }
    if (flag == "--leaf-depth") {
      config.leaf_depth = std::stoi(argv[++index]);
    } else if (flag == "--iterations") {
      config.iterations = std::stoi(argv[++index]);
    } else if (flag == "--sample-count") {
      config.sample_count = static_cast<std::size_t>(std::stoull(argv[++index]));
    } else if (flag == "--seed") {
      config.seed = std::stoull(argv[++index]);
    } else {
      throw std::runtime_error("unknown benchmark argument: " + flag);
    }
  }
  if (config.leaf_depth < 1 || config.leaf_depth > 7) {
    throw std::runtime_error("--leaf-depth must be in [1, 7]");
  }
  if (config.iterations <= 0) {
    throw std::runtime_error("--iterations must be positive");
  }
  return config;
}

std::vector<glm::ivec3> dense_coordinates(int depth) {
  const int resolution = 1 << depth;
  const std::size_t count =
      static_cast<std::size_t>(resolution) * resolution * resolution;
  std::vector<glm::ivec3> coordinates;
  coordinates.reserve(count);
  for (int z = 0; z < resolution; ++z) {
    for (int y = 0; y < resolution; ++y) {
      for (int x = 0; x < resolution; ++x) {
        coordinates.push_back({x, y, z});
      }
    }
  }
  return coordinates;
}

}  // namespace

int main(int argc, char** argv) {
  const Config config = parse_config(argc, argv);
  svo::BuildOptions build_options;
  build_options.max_depth = config.leaf_depth;
  const svo::Octree tree =
      svo::Octree::from_voxels_cpu(dense_coordinates(config.leaf_depth), build_options);

  svo::VoxelAdjacency adjacency;
  const double adjacency_build_ms = svo_bench::time_wall_ms([&]() {
    adjacency = svo::build_voxel_adjacency(tree);
  });

  std::vector<float> values(static_cast<std::size_t>(tree.num_leaves()));
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = std::sin(static_cast<float>(index) * 0.001f);
  }
  const std::vector<float> zero_scalar{0.0f};
  const std::vector<float> one_scalar{1.0f};
  const std::vector<float> zero_gradient(values.size(), 0.0f);
  svo_bench::CudaStream stream;
  const auto stream_handle =
      reinterpret_cast<svo::CudaStreamHandle>(stream.get());

  svo::DeviceBuffer<std::uint32_t> device_sources;
  svo::DeviceBuffer<std::uint32_t> device_destinations;
  svo::DeviceBuffer<float> device_weights;
  svo::DeviceBuffer<std::uint8_t> device_axes;
  svo::DeviceBuffer<float> device_values;
  svo::DeviceBuffer<float> device_loss;
  svo::DeviceBuffer<float> device_normalizer;
  svo::DeviceBuffer<float> device_grad_loss;
  svo::DeviceBuffer<float> device_gradient;
  const float upload_ms = svo_bench::time_cuda_ms(stream.get(), [&]() {
    device_sources = svo::DeviceBuffer<std::uint32_t>::from_host(
        adjacency.sources(), svo::Device::CUDA, stream_handle);
    device_destinations = svo::DeviceBuffer<std::uint32_t>::from_host(
        adjacency.destinations(), svo::Device::CUDA, stream_handle);
    device_weights = svo::DeviceBuffer<float>::from_host(
        adjacency.weights(), svo::Device::CUDA, stream_handle);
    device_axes = svo::DeviceBuffer<std::uint8_t>::from_host(
        adjacency.axes(), svo::Device::CUDA, stream_handle);
    device_values = svo::DeviceBuffer<float>::from_host(
        values, svo::Device::CUDA, stream_handle);
    device_loss = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA, stream_handle);
    device_normalizer = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA, stream_handle);
    device_grad_loss = svo::DeviceBuffer<float>::from_host(
        one_scalar, svo::Device::CUDA, stream_handle);
    device_gradient = svo::DeviceBuffer<float>::from_host(
        zero_gradient, svo::Device::CUDA, stream_handle);
  });

  const svo::VoxelAdjacencyDeviceView view{
      device_sources.data(),
      device_destinations.data(),
      device_weights.data(),
      device_axes.data(),
      adjacency.num_edges(),
      adjacency.minimum_payload_rows()};
  svo::VoxelLossOptions loss_options;
  loss_options.penalty = svo::VoxelPenalty::Huber;
  loss_options.sample_count = config.sample_count;
  loss_options.seed = config.seed;

  const float forward_ms = svo_bench::time_cuda_ms(stream.get(), [&]() {
    for (int iteration = 0; iteration < config.iterations; ++iteration) {
      svo_bench::check(
          cudaMemsetAsync(device_loss.data(), 0, sizeof(float), stream.get()),
          "cudaMemsetAsync loss");
      svo_bench::check(
          cudaMemsetAsync(device_normalizer.data(), 0, sizeof(float), stream.get()),
          "cudaMemsetAsync normalizer");
      svo::voxel_neighbor_loss_forward_cuda(
          view,
          device_values.data(),
          nullptr,
          device_loss.data(),
          device_normalizer.data(),
          values.size(),
          1,
          loss_options,
          stream_handle);
    }
  }) / static_cast<float>(config.iterations);

  const float backward_ms = svo_bench::time_cuda_ms(stream.get(), [&]() {
    for (int iteration = 0; iteration < config.iterations; ++iteration) {
      svo_bench::check(
          cudaMemsetAsync(
              device_gradient.data(),
              0,
              device_gradient.size_bytes(),
              stream.get()),
          "cudaMemsetAsync gradient");
      svo::voxel_neighbor_loss_backward_cuda(
          view,
          device_values.data(),
          nullptr,
          device_grad_loss.data(),
          device_normalizer.data(),
          device_gradient.data(),
          values.size(),
          1,
          loss_options,
          stream_handle);
    }
  }) / static_cast<float>(config.iterations);

  std::cout << "voxel regularization\n";
  std::cout << "  leaf_depth: " << config.leaf_depth << '\n';
  std::cout << "  leaves: " << tree.num_leaves() << '\n';
  std::cout << "  edges: " << adjacency.num_edges() << '\n';
  std::cout << "  adjacency_bytes: " << adjacency.memory_bytes() << '\n';
  std::cout << "  sample_count: "
            << (config.sample_count == 0 ? adjacency.num_edges() : std::min(config.sample_count, adjacency.num_edges()))
            << '\n';
  std::cout << "  adjacency_build_ms: " << adjacency_build_ms << '\n';
  std::cout << "  upload_ms: " << upload_ms << '\n';
  std::cout << "  forward_ms: " << forward_ms << '\n';
  std::cout << "  backward_ms: " << backward_ms << '\n';
  return 0;
}
