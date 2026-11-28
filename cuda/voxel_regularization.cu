#include <svo/VoxelRegularization.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>

#include <cuda_runtime.h>

#include <svo/Error.hpp>

namespace svo {
namespace {

constexpr int kBlockSize = 256;
constexpr int kMaximumBlocks = 65535;

void check_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw Error(std::string(operation) + " failed: " + cudaGetErrorString(result));
  }
}

void validate_cuda_arguments(
    const VoxelAdjacencyDeviceView& adjacency,
    const float* values,
    std::size_t payload_rows,
    std::size_t channels,
    const VoxelLossOptions& options) {
  if (channels == 0) {
    throw ValidationError("voxel values must have at least one channel");
  }
  if (payload_rows < adjacency.minimum_payload_rows) {
    throw ValidationError("voxel values do not contain every adjacency payload row");
  }
  if (payload_rows != 0 && values == nullptr) {
    throw ValidationError("voxel values pointer cannot be null");
  }
  if (!std::isfinite(options.huber_delta) || options.huber_delta <= 0.0f) {
    throw ValidationError("huber_delta must be finite and positive");
  }
  for (float axis_weight : options.axis_weights) {
    if (!std::isfinite(axis_weight) || axis_weight < 0.0f) {
      throw ValidationError("axis weights must be finite and non-negative");
    }
  }
  if (adjacency.num_edges != 0 &&
      (adjacency.sources == nullptr || adjacency.destinations == nullptr ||
       adjacency.weights == nullptr || adjacency.axes == nullptr)) {
    throw ValidationError("voxel adjacency device pointers cannot be null");
  }
}

std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ull;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
  return value ^ (value >> 31);
}

struct EdgeSelection {
  std::size_t count = 0;
  std::uint64_t start = 0;
  std::uint64_t stride = 1;
};

EdgeSelection edge_selection(
    std::size_t edge_count,
    std::size_t requested_count,
    std::uint64_t seed) {
  EdgeSelection selection;
  selection.count = requested_count == 0 ? edge_count : std::min(requested_count, edge_count);
  if (selection.count == 0 || selection.count == edge_count || edge_count <= 1) {
    return selection;
  }

  const std::uint64_t count = static_cast<std::uint64_t>(edge_count);
  selection.start = splitmix64(seed) % count;
  selection.stride = (splitmix64(seed ^ 0xd1b54a32d192ed03ull) % count) | 1ull;
  while (std::gcd(selection.stride, count) != 1ull) {
    selection.stride += 2ull;
    if (selection.stride >= count) {
      selection.stride %= count;
      if (selection.stride == 0) {
        selection.stride = 1;
      }
    }
  }
  return selection;
}

__device__ float penalty_value(float difference, int penalty, float huber_delta) {
  const float absolute = fabsf(difference);
  if (penalty == static_cast<int>(VoxelPenalty::L1)) {
    return absolute;
  }
  if (penalty == static_cast<int>(VoxelPenalty::L2)) {
    return difference * difference;
  }
  return absolute <= huber_delta
      ? 0.5f * difference * difference
      : huber_delta * (absolute - 0.5f * huber_delta);
}

__device__ float penalty_derivative(float difference, int penalty, float huber_delta) {
  if (penalty == static_cast<int>(VoxelPenalty::L1)) {
    return difference > 0.0f ? 1.0f : (difference < 0.0f ? -1.0f : 0.0f);
  }
  if (penalty == static_cast<int>(VoxelPenalty::L2)) {
    return 2.0f * difference;
  }
  const float absolute = fabsf(difference);
  if (absolute <= huber_delta) {
    return difference;
  }
  return difference > 0.0f ? huber_delta : -huber_delta;
}

__global__ void voxel_neighbor_loss_forward_kernel(
    VoxelAdjacencyDeviceView adjacency,
    const float* values,
    const float* importance,
    float* loss,
    float* normalizer,
    std::size_t channels,
    std::size_t selected_count,
    std::uint64_t start,
    std::uint64_t stride,
    int penalty,
    float huber_delta,
    float axis_weight_x,
    float axis_weight_y,
    float axis_weight_z) {
  __shared__ float numerator_values[kBlockSize];
  __shared__ float denominator_values[kBlockSize];

  const std::size_t global_index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t global_stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const float axis_weights[3] = {axis_weight_x, axis_weight_y, axis_weight_z};
  float numerator = 0.0f;
  float denominator = 0.0f;

  for (std::size_t selected_index = global_index;
       selected_index < selected_count;
       selected_index += global_stride) {
    const std::size_t edge_index = static_cast<std::size_t>(
        (start + static_cast<std::uint64_t>(selected_index) * stride) %
        static_cast<std::uint64_t>(adjacency.num_edges));
    const std::uint32_t source = adjacency.sources[edge_index];
    const std::uint32_t destination = adjacency.destinations[edge_index];
    const std::uint8_t axis = adjacency.axes[edge_index];
    const float geometric_weight = adjacency.weights[edge_index] * axis_weights[axis];
    if (geometric_weight == 0.0f) {
      continue;
    }

    const float pair_importance = importance == nullptr
        ? 1.0f
        : 0.5f * (importance[source] + importance[destination]);
    float edge_loss = 0.0f;
    for (std::size_t channel = 0; channel < channels; ++channel) {
      const float difference =
          values[static_cast<std::size_t>(source) * channels + channel] -
          values[static_cast<std::size_t>(destination) * channels + channel];
      edge_loss += penalty_value(difference, penalty, huber_delta);
    }
    numerator += geometric_weight * pair_importance * edge_loss / static_cast<float>(channels);
    denominator += geometric_weight;
  }

  numerator_values[threadIdx.x] = numerator;
  denominator_values[threadIdx.x] = denominator;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      numerator_values[threadIdx.x] += numerator_values[threadIdx.x + offset];
      denominator_values[threadIdx.x] += denominator_values[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(loss, numerator_values[0]);
    atomicAdd(normalizer, denominator_values[0]);
  }
}

__global__ void finalize_voxel_neighbor_loss_kernel(
    float* loss,
    const float* normalizer,
    int reduction) {
  if (blockIdx.x == 0 && threadIdx.x == 0 &&
      reduction == static_cast<int>(VoxelReduction::Mean)) {
    *loss = *normalizer > 0.0f ? *loss / *normalizer : 0.0f;
  }
}

__global__ void voxel_neighbor_loss_backward_kernel(
    VoxelAdjacencyDeviceView adjacency,
    const float* values,
    const float* importance,
    const float* grad_loss,
    const float* normalizer,
    float* grad_values,
    std::size_t channels,
    std::size_t selected_count,
    std::uint64_t start,
    std::uint64_t stride,
    int penalty,
    float huber_delta,
    float axis_weight_x,
    float axis_weight_y,
    float axis_weight_z,
    int reduction) {
  const std::size_t global_index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t global_stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const float axis_weights[3] = {axis_weight_x, axis_weight_y, axis_weight_z};
  const float reduction_scale =
      reduction == static_cast<int>(VoxelReduction::Mean)
      ? (*normalizer > 0.0f ? *grad_loss / *normalizer : 0.0f)
      : *grad_loss;

  for (std::size_t selected_index = global_index;
       selected_index < selected_count;
       selected_index += global_stride) {
    const std::size_t edge_index = static_cast<std::size_t>(
        (start + static_cast<std::uint64_t>(selected_index) * stride) %
        static_cast<std::uint64_t>(adjacency.num_edges));
    const std::uint32_t source = adjacency.sources[edge_index];
    const std::uint32_t destination = adjacency.destinations[edge_index];
    const std::uint8_t axis = adjacency.axes[edge_index];
    const float pair_importance = importance == nullptr
        ? 1.0f
        : 0.5f * (importance[source] + importance[destination]);
    const float edge_scale =
        reduction_scale * adjacency.weights[edge_index] * axis_weights[axis] *
        pair_importance / static_cast<float>(channels);
    if (edge_scale == 0.0f) {
      continue;
    }

    for (std::size_t channel = 0; channel < channels; ++channel) {
      const std::size_t source_offset =
          static_cast<std::size_t>(source) * channels + channel;
      const std::size_t destination_offset =
          static_cast<std::size_t>(destination) * channels + channel;
      const float difference = values[source_offset] - values[destination_offset];
      const float gradient =
          edge_scale * penalty_derivative(difference, penalty, huber_delta);
      atomicAdd(grad_values + source_offset, gradient);
      atomicAdd(grad_values + destination_offset, -gradient);
    }
  }
}

int block_count(std::size_t count) noexcept {
  const std::size_t required = (count + kBlockSize - 1) / kBlockSize;
  return static_cast<int>(std::min<std::size_t>(required, kMaximumBlocks));
}

}  // namespace

void voxel_neighbor_loss_forward_cuda(
    const VoxelAdjacencyDeviceView& adjacency,
    const float* values,
    const float* importance,
    float* loss,
    float* normalizer,
    std::size_t payload_rows,
    std::size_t channels,
    const VoxelLossOptions& options,
    CudaStreamHandle stream) {
  validate_cuda_arguments(adjacency, values, payload_rows, channels, options);
  if (loss == nullptr) {
    throw ValidationError("voxel loss output pointer cannot be null");
  }
  if (normalizer == nullptr) {
    throw ValidationError("voxel loss normalizer pointer cannot be null");
  }
  const EdgeSelection selection =
      edge_selection(adjacency.num_edges, options.sample_count, options.seed);
  if (selection.count == 0) {
    return;
  }

  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  voxel_neighbor_loss_forward_kernel<<<block_count(selection.count), kBlockSize, 0, cuda_stream>>>(
      adjacency,
      values,
      importance,
      loss,
      normalizer,
      channels,
      selection.count,
      selection.start,
      selection.stride,
      static_cast<int>(options.penalty),
      options.huber_delta,
      options.axis_weights[0],
      options.axis_weights[1],
      options.axis_weights[2]);
  check_cuda(cudaGetLastError(), "voxel_neighbor_loss_forward_kernel launch");
  finalize_voxel_neighbor_loss_kernel<<<1, 1, 0, cuda_stream>>>(
      loss,
      normalizer,
      static_cast<int>(options.reduction));
  check_cuda(cudaGetLastError(), "finalize_voxel_neighbor_loss_kernel launch");
}

void voxel_neighbor_loss_backward_cuda(
    const VoxelAdjacencyDeviceView& adjacency,
    const float* values,
    const float* importance,
    const float* grad_loss,
    const float* normalizer,
    float* grad_values,
    std::size_t payload_rows,
    std::size_t channels,
    const VoxelLossOptions& options,
    CudaStreamHandle stream) {
  validate_cuda_arguments(adjacency, values, payload_rows, channels, options);
  if (grad_values == nullptr && (payload_rows != 0 || adjacency.num_edges != 0)) {
    throw ValidationError("voxel loss output pointer cannot be null");
  }
  if (grad_loss == nullptr || normalizer == nullptr) {
    throw ValidationError("voxel loss gradient and normalizer pointers cannot be null");
  }
  const EdgeSelection selection =
      edge_selection(adjacency.num_edges, options.sample_count, options.seed);
  if (selection.count == 0) {
    return;
  }

  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  voxel_neighbor_loss_backward_kernel<<<block_count(selection.count), kBlockSize, 0, cuda_stream>>>(
      adjacency,
      values,
      importance,
      grad_loss,
      normalizer,
      grad_values,
      channels,
      selection.count,
      selection.start,
      selection.stride,
      static_cast<int>(options.penalty),
      options.huber_delta,
      options.axis_weights[0],
      options.axis_weights[1],
      options.axis_weights[2],
      static_cast<int>(options.reduction));
  check_cuda(cudaGetLastError(), "voxel_neighbor_loss_backward_kernel launch");
}

}  // namespace svo
