#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <svo/Octree.hpp>

namespace svo {

enum class VoxelPenalty {
  L1,
  L2,
  Huber,
};

enum class VoxelReduction {
  Sum,
  Mean,
};

class VoxelAdjacency final {
 public:
  VoxelAdjacency() = default;
  VoxelAdjacency(
      std::size_t num_leaves,
      std::uint64_t topology_signature,
      std::vector<std::uint32_t> sources,
      std::vector<std::uint32_t> destinations,
      std::vector<float> weights,
      std::vector<std::uint8_t> axes);

  std::size_t num_edges() const noexcept { return sources_.size(); }
  std::size_t num_leaves() const noexcept { return num_leaves_; }
  std::size_t minimum_payload_rows() const noexcept { return minimum_payload_rows_; }
  std::size_t memory_bytes() const noexcept;
  std::uint64_t topology_signature() const noexcept { return topology_signature_; }

  const std::vector<std::uint32_t>& sources() const noexcept { return sources_; }
  const std::vector<std::uint32_t>& destinations() const noexcept { return destinations_; }
  const std::vector<float>& weights() const noexcept { return weights_; }
  const std::vector<std::uint8_t>& axes() const noexcept { return axes_; }

  void validate() const;

 private:
  std::size_t num_leaves_ = 0;
  std::size_t minimum_payload_rows_ = 0;
  std::uint64_t topology_signature_ = 0;
  std::vector<std::uint32_t> sources_;
  std::vector<std::uint32_t> destinations_;
  std::vector<float> weights_;
  std::vector<std::uint8_t> axes_;
};

struct VoxelLossOptions {
  VoxelPenalty penalty = VoxelPenalty::L2;
  VoxelReduction reduction = VoxelReduction::Mean;
  float huber_delta = 0.1f;
  float axis_weights[3] = {1.0f, 1.0f, 1.0f};
  std::size_t sample_count = 0;
  std::uint64_t seed = 0;
};

VoxelAdjacency build_voxel_adjacency(const Octree& octree);

float voxel_neighbor_loss_float(
    const VoxelAdjacency& adjacency,
    const float* values,
    std::size_t payload_rows,
    std::size_t channels,
    const float* importance,
    const VoxelLossOptions& options = {});

double voxel_neighbor_loss_double(
    const VoxelAdjacency& adjacency,
    const double* values,
    std::size_t payload_rows,
    std::size_t channels,
    const double* importance,
    const VoxelLossOptions& options = {});

struct VoxelAdjacencyDeviceView {
  const std::uint32_t* sources = nullptr;
  const std::uint32_t* destinations = nullptr;
  const float* weights = nullptr;
  const std::uint8_t* axes = nullptr;
  std::size_t num_edges = 0;
  std::size_t minimum_payload_rows = 0;
};

#if SVO_ENABLE_CUDA
void voxel_neighbor_loss_forward_cuda(
    const VoxelAdjacencyDeviceView& adjacency,
    const float* values,
    const float* importance,
    float* loss,
    float* normalizer,
    std::size_t payload_rows,
    std::size_t channels,
    const VoxelLossOptions& options,
    CudaStreamHandle stream = nullptr);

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
    CudaStreamHandle stream = nullptr);
#endif

}  // namespace svo
