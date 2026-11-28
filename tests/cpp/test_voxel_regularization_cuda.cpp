#include <svo/Builder.hpp>
#include <svo/DeviceBuffer.hpp>
#include <svo/Octree.hpp>
#include <svo/VoxelRegularization.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void require_close(double actual, double expected, double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << message << ": actual=" << actual << " expected=" << expected << '\n';
    std::exit(1);
  }
}

svo::Octree dense_two_by_two_tree(svo::BranchingMode branching = svo::BranchingMode::Octree8) {
  svo::BuildOptions options;
  options.branching = branching;
  options.max_depth = branching == svo::BranchingMode::Wide4 ? 2 : 1;
  return svo::Octree::from_voxels_cpu(
      {
          {0, 0, 0},
          {1, 0, 0},
          {0, 1, 0},
          {1, 1, 0},
          {0, 0, 1},
          {1, 0, 1},
          {0, 1, 1},
          {1, 1, 1},
      },
      options);
}

svo::VoxelAdjacencyDeviceView device_view(
    const svo::VoxelAdjacency& adjacency,
    const svo::DeviceBuffer<std::uint32_t>& sources,
    const svo::DeviceBuffer<std::uint32_t>& destinations,
    const svo::DeviceBuffer<float>& weights,
    const svo::DeviceBuffer<std::uint8_t>& axes) {
  return {
      sources.data(),
      destinations.data(),
      weights.data(),
      axes.data(),
      adjacency.num_edges(),
      adjacency.minimum_payload_rows()};
}

void test_forward_backward_and_stream(svo::BranchingMode branching) {
  const svo::VoxelAdjacency adjacency =
      svo::build_voxel_adjacency(dense_two_by_two_tree(branching));
  const std::vector<float> values{0.0f, 1.0f, 2.0f, 4.0f, 1.0f, 3.0f, 5.0f, 8.0f};
  const std::vector<float> importance{1.0f, 0.5f, 1.0f, 0.25f, 0.5f, 1.0f, 0.75f, 1.0f};
  const std::vector<float> zero_scalar{0.0f};
  const std::vector<float> zero_grad(values.size(), 0.0f);

  cudaStream_t stream = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
  const auto stream_handle = reinterpret_cast<svo::CudaStreamHandle>(stream);
  {
    const auto sources = svo::DeviceBuffer<std::uint32_t>::from_host(
        adjacency.sources(), svo::Device::CUDA, stream_handle);
    const auto destinations = svo::DeviceBuffer<std::uint32_t>::from_host(
        adjacency.destinations(), svo::Device::CUDA, stream_handle);
    const auto weights = svo::DeviceBuffer<float>::from_host(
        adjacency.weights(), svo::Device::CUDA, stream_handle);
    const auto axes = svo::DeviceBuffer<std::uint8_t>::from_host(
        adjacency.axes(), svo::Device::CUDA, stream_handle);
    const auto device_values = svo::DeviceBuffer<float>::from_host(
        values, svo::Device::CUDA, stream_handle);
    const auto device_importance = svo::DeviceBuffer<float>::from_host(
        importance, svo::Device::CUDA, stream_handle);
    auto device_loss = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA, stream_handle);
    auto device_normalizer = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA, stream_handle);
    auto device_gradient = svo::DeviceBuffer<float>::from_host(
        zero_grad, svo::Device::CUDA, stream_handle);

    svo::VoxelLossOptions options;
    options.penalty = svo::VoxelPenalty::Huber;
    options.huber_delta = 0.5f;
    const svo::VoxelAdjacencyDeviceView view =
        device_view(adjacency, sources, destinations, weights, axes);
    svo::voxel_neighbor_loss_forward_cuda(
        view,
        device_values.data(),
        device_importance.data(),
        device_loss.data(),
        device_normalizer.data(),
        values.size(),
        1,
        options,
        stream_handle);

    const float expected = svo::voxel_neighbor_loss_float(
        adjacency,
        values.data(),
        values.size(),
        1,
        importance.data(),
        options);
    const std::vector<float> actual = device_loss.to_host(stream_handle);
    require_close(actual[0], expected, 1e-5, "CUDA forward should match CPU");

    const std::vector<float> grad_loss{1.0f};
    const auto device_grad_loss = svo::DeviceBuffer<float>::from_host(
        grad_loss, svo::Device::CUDA, stream_handle);
    svo::voxel_neighbor_loss_backward_cuda(
        view,
        device_values.data(),
        device_importance.data(),
        device_grad_loss.data(),
        device_normalizer.data(),
        device_gradient.data(),
        values.size(),
        1,
        options,
        stream_handle);
    const std::vector<float> gradient = device_gradient.to_host(stream_handle);

    constexpr float epsilon = 1.0e-3f;
    for (std::size_t index = 0; index < values.size(); ++index) {
      std::vector<float> positive = values;
      std::vector<float> negative = values;
      positive[index] += epsilon;
      negative[index] -= epsilon;
      const float positive_loss = svo::voxel_neighbor_loss_float(
          adjacency,
          positive.data(),
          positive.size(),
          1,
          importance.data(),
          options);
      const float negative_loss = svo::voxel_neighbor_loss_float(
          adjacency,
          negative.data(),
          negative.size(),
          1,
          importance.data(),
          options);
      const float finite_difference =
          (positive_loss - negative_loss) / (2.0f * epsilon);
      require_close(
          gradient[index],
          finite_difference,
          2e-4,
          "CUDA backward should match finite difference");
    }
  }
  require(cudaStreamDestroy(stream) == cudaSuccess, "cudaStreamDestroy failed");
}

void test_sampled_forward_is_deterministic() {
  const svo::VoxelAdjacency adjacency =
      svo::build_voxel_adjacency(dense_two_by_two_tree());
  const std::vector<float> values{0.0f, 1.0f, 2.0f, 4.0f, 1.0f, 3.0f, 5.0f, 8.0f};
  const std::vector<float> zero_scalar{0.0f};
  const auto sources = svo::DeviceBuffer<std::uint32_t>::from_host(
      adjacency.sources(), svo::Device::CUDA);
  const auto destinations = svo::DeviceBuffer<std::uint32_t>::from_host(
      adjacency.destinations(), svo::Device::CUDA);
  const auto weights = svo::DeviceBuffer<float>::from_host(
      adjacency.weights(), svo::Device::CUDA);
  const auto axes = svo::DeviceBuffer<std::uint8_t>::from_host(
      adjacency.axes(), svo::Device::CUDA);
  const auto device_values =
      svo::DeviceBuffer<float>::from_host(values, svo::Device::CUDA);
  const svo::VoxelAdjacencyDeviceView view =
      device_view(adjacency, sources, destinations, weights, axes);

  svo::VoxelLossOptions options;
  options.sample_count = 5;
  options.seed = 17;
  const float expected = svo::voxel_neighbor_loss_float(
      adjacency,
      values.data(),
      values.size(),
      1,
      nullptr,
      options);
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto loss = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA);
    auto normalizer = svo::DeviceBuffer<float>::from_host(
        zero_scalar, svo::Device::CUDA);
    svo::voxel_neighbor_loss_forward_cuda(
        view,
        device_values.data(),
        nullptr,
        loss.data(),
        normalizer.data(),
        values.size(),
        1,
        options);
    require_close(loss.to_host()[0], expected, 1e-5, "sampled CUDA forward should be deterministic");
  }
}

}  // namespace

int main() {
  test_forward_backward_and_stream(svo::BranchingMode::Octree8);
  test_forward_backward_and_stream(svo::BranchingMode::Wide4);
  test_sampled_forward_is_deterministic();
  return 0;
}
