#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <svo/Octree.hpp>

namespace svo {

struct MaskedBrickStats {
  std::size_t full_bricks = 0;
  std::size_t masked_bricks = 0;
  std::size_t sparse_bricks = 0;
  std::size_t indexed_leaves = 0;
  std::size_t fallback_leaves = 0;
  std::uint64_t fallback_voxels = 0;  // Finest-grid coverage, saturated at UINT64_MAX.
  std::size_t object_bytes = 0;
  std::size_t directory_bytes = 0;
  std::size_t directory_empty_slots = 0;
  std::size_t header_bytes = 0;
  std::size_t mask_bytes = 0;
  std::size_t sparse_slot_bytes = 0;
  std::size_t leaf_id_bytes = 0;
  std::size_t payload_bytes = 0;
  std::size_t retained_tree_bytes = 0;
  bool dense_directory = false;

  std::size_t index_bytes() const noexcept {
    return object_bytes + directory_bytes + header_bytes + mask_bytes + sparse_slot_bytes +
        leaf_id_bytes + payload_bytes;
  }
};

// CPU point-query sidecar derived from host descriptors. A mixed-depth index retains
// shared ownership of its source for coarse lookups. The source must remain immutable.
class MaskedBrickIndex {
 public:
  explicit MaskedBrickIndex(std::shared_ptr<const Octree> source, int brick_edge);

  // Finest-grid coordinates in [0, 2^max_depth) and world points in the half-open root.
  // Both return -1 on a miss, or the original leaf ID / payload row on a hit.
  std::int32_t query_voxel(glm::ivec3 voxel, bool return_payload_index = false) const noexcept;
  std::int32_t query_point(const glm::vec3& point, bool return_payload_index = false) const noexcept;
  std::vector<std::int32_t> query_points(
      const std::vector<glm::vec3>& points, bool return_payload_indices = false) const;

  MaskedBrickStats stats() const noexcept;

 private:
  enum class Encoding : std::uint8_t { Full, Masked, Sparse };

  struct Header {
    std::uint32_t topology_offset = 0;
    std::uint32_t leaf_base = 0;
    std::uint16_t count = 0;
    Encoding encoding = Encoding::Full;
    bool explicit_ids = false;
  };

  std::int32_t query_valid_voxel(glm::ivec3 voxel, bool return_payload) const noexcept;
  std::int32_t find_leaf_in_brick(const Header& header, int slot) const noexcept;

  RootBounds bounds_;
  int resolution_;
  int brick_shift_;
  glm::ivec3 directory_min_{0};
  glm::ivec3 directory_size_{1};
  std::vector<std::uint32_t> dense_directory_;
  std::vector<glm::ivec3> sparse_directory_;
  std::vector<Header> headers_;
  std::vector<std::uint64_t> masks_;
  std::vector<std::uint8_t> sparse_slots4_;
  std::vector<std::uint16_t> sparse_slots8_;
  std::vector<std::uint32_t> leaf_ids_;
  std::vector<std::uint32_t> remap_;
  std::shared_ptr<const Octree> fallback_;
  std::size_t indexed_leaves_ = 0;
  std::size_t fallback_leaves_ = 0;
  std::uint64_t fallback_voxels_ = 0;
};

}  // namespace svo
