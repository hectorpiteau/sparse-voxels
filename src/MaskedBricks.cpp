#include <svo/MaskedBricks.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

#include <svo/Error.hpp>

#include "PointQueryInternal.hpp"

namespace svo {
namespace {

constexpr auto kNoBrick = std::numeric_limits<std::uint32_t>::max();
constexpr auto kMaxCoverage = std::numeric_limits<std::uint64_t>::max();

constexpr std::array<int, 8> kMortonAxis{0, 1, 8, 9, 64, 65, 72, 73};

glm::ivec3 brick_coord(glm::ivec3 voxel, int shift) noexcept {
  return {voxel.x >> shift, voxel.y >> shift, voxel.z >> shift};
}

int local_slot(glm::ivec3 voxel, int shift) noexcept {
  const int mask = (1 << shift) - 1;
  return kMortonAxis[voxel.x & mask] | (kMortonAxis[voxel.y & mask] << 1) |
      (kMortonAxis[voxel.z & mask] << 2);
}

bool coord_less(glm::ivec3 lhs, glm::ivec3 rhs) noexcept {
  if (lhs.z != rhs.z) {
    return lhs.z < rhs.z;
  }
  if (lhs.y != rhs.y) {
    return lhs.y < rhs.y;
  }
  return lhs.x < rhs.x;
}

std::size_t dense_offset(glm::ivec3 brick, glm::ivec3 size) noexcept {
  return (static_cast<std::size_t>(brick.z) * size.y + brick.y) * size.x + brick.x;
}

bool in_grid(glm::ivec3 coord, glm::ivec3 size) noexcept {
  return static_cast<std::uint32_t>(coord.x) < static_cast<std::uint32_t>(size.x) &&
      static_cast<std::uint32_t>(coord.y) < static_cast<std::uint32_t>(size.y) &&
      static_cast<std::uint32_t>(coord.z) < static_cast<std::uint32_t>(size.z);
}

template <typename T>
std::size_t bytes(const std::vector<T>& vector) noexcept {
  return vector.capacity() * sizeof(T);
}

struct FineLeaf {
  glm::ivec3 brick;
  int slot;
  std::uint32_t id;
};

// Reconstruct coordinates from descriptors so conversion also supports V1 trees
// with no leaf specs. Verify topology while visiting, including signed ID bounds.
template <typename Descriptor, typename VisitLeaf>
void visit_source(
    const std::vector<Descriptor>& nodes, std::size_t leaves, int depth, int branch_shift,
    const VisitLeaf& visit_leaf) {
  if (nodes.empty()) {
    return;
  }
  if (depth == 0) {
    if (leaves > 1 || nodes.size() != 1) {
      throw ValidationError("invalid depth-zero tree for masked bricks");
    }
    if (leaves == 1) {
      visit_leaf(glm::ivec3{0}, 0, 0);
    }
    return;
  }

  std::vector<bool> seen_nodes(nodes.size());
  std::vector<bool> seen_leaves(leaves);
  const int axis_mask = (1 << branch_shift) - 1;
  const auto visit_node = [&](const auto& self, std::size_t node, glm::ivec3 origin, int remaining) -> void {
    if (remaining < branch_shift || seen_nodes[node]) {
      throw ValidationError("masked bricks require an acyclic tree within its declared depth");
    }
    seen_nodes[node] = true;
    const auto descriptor = nodes[node];
    std::uint64_t occupied = descriptor.child_mask();
    std::size_t next_node = descriptor.child_base();
    std::size_t next_leaf = descriptor.payload_base();
    const int child_remaining = remaining - branch_shift;
    while (occupied != 0) {
      const int child = std::countr_zero(occupied);
      const glm::ivec3 offset{
          (child & axis_mask) << child_remaining,
          ((child >> branch_shift) & axis_mask) << child_remaining,
          ((child >> (2 * branch_shift)) & axis_mask) << child_remaining};
      if ((descriptor.leaf_mask() & (1ull << child)) != 0) {
        if (seen_leaves[next_leaf]) {
          throw ValidationError("masked bricks require each leaf ID to have one location");
        }
        seen_leaves[next_leaf] = true;
        visit_leaf(origin + offset, child_remaining, static_cast<std::uint32_t>(next_leaf));
        ++next_leaf;
      } else {
        self(self, next_node++, origin + offset, child_remaining);
      }
      occupied &= occupied - 1;
    }
  };
  visit_node(visit_node, 0, glm::ivec3{0}, depth);
  if (std::ranges::find(seen_nodes, false) != seen_nodes.end() ||
      std::ranges::find(seen_leaves, false) != seen_leaves.end()) {
    throw ValidationError("masked bricks require all descriptors and leaves to be reachable");
  }
}

template <typename Slot>
int find_sparse_slot(const std::vector<Slot>& slots, std::size_t offset, int count, int slot) noexcept {
  const auto begin = slots.begin() + offset;
  const auto end = begin + count;
  const auto found = std::lower_bound(begin, end, static_cast<Slot>(slot));
  return found != end && *found == slot ? static_cast<int>(found - begin) : -1;
}

}  // namespace

MaskedBrickIndex::MaskedBrickIndex(std::shared_ptr<const Octree> source, int brick_edge) {
  if (!source || (brick_edge != 4 && brick_edge != 8)) {
    throw ValidationError("masked bricks require a source tree and a brick edge of 4 or 8");
  }
  source->validate();
  if (source->max_depth() > 30 ||
      source->num_leaves() > std::numeric_limits<std::int32_t>::max()) {
    throw ValidationError("masked bricks require max_depth <= 30 and signed 32-bit leaf IDs");
  }
  bounds_ = source->root_bounds();
  const glm::vec3 extent = bounds_[1] - bounds_[0];
  if (!std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z)) {
    throw ValidationError("masked bricks require a finite root extent");
  }
  resolution_ = 1 << source->max_depth();
  brick_shift_ = brick_edge == 4 ? 2 : 3;
  const int local_depth = std::min(source->max_depth(), brick_shift_);
  const int valid_slots = 1 << (3 * local_depth);
  const int mask_words = 1 << (3 * brick_shift_ - 6);

  const auto& payload_indices = source->leaf_payload_indices();
  bool identity = true;
  for (std::size_t id = 0; id < payload_indices.size(); ++id) {
    if (payload_indices[id] > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
      throw ValidationError("masked bricks require signed 32-bit payload indices");
    }
    identity &= payload_indices[id] == id;
  }

  std::vector<FineLeaf> fine;
  const auto visit_leaf = [&](glm::ivec3 origin, int remaining, std::uint32_t id) {
    if (remaining == 0) {
      fine.push_back({brick_coord(origin, brick_shift_), local_slot(origin, brick_shift_), id});
    } else {
      ++fallback_leaves_;
      const int exponent = 3 * remaining;
      const auto volume = exponent < 64 ? 1ull << exponent : kMaxCoverage;
      fallback_voxels_ += std::min(kMaxCoverage - fallback_voxels_, static_cast<std::uint64_t>(volume));
    }
  };
  if (source->branching() == BranchingMode::Wide4) {
    visit_source(source->wide_nodes(), payload_indices.size(), source->max_depth(), 2, visit_leaf);
  } else {
    visit_source(source->nodes(), payload_indices.size(), source->max_depth(), 1, visit_leaf);
  }
  indexed_leaves_ = fine.size();
  if (fallback_leaves_ != 0) {
    fallback_ = source;
  } else if (!identity) {
    remap_ = payload_indices;
  }

  std::sort(fine.begin(), fine.end(), [](const FineLeaf& lhs, const FineLeaf& rhs) {
    return lhs.brick == rhs.brick ? lhs.slot < rhs.slot : coord_less(lhs.brick, rhs.brick);
  });
  glm::ivec3 min_brick{resolution_};
  glm::ivec3 max_brick{0};
  for (std::size_t start = 0, end = 0; start < fine.size(); start = end) {
    const auto& first = fine[start];
    bool consecutive = true;
    end = start + 1;
    while (end < fine.size() && fine[end].brick == first.brick) {
      consecutive &= fine[end].id == first.id + (end - start);
      ++end;
    }
    const std::size_t count = end - start;
    Header header;
    header.count = static_cast<std::uint16_t>(count);
    header.explicit_ids = !consecutive;
    header.leaf_base = consecutive ? first.id : static_cast<std::uint32_t>(leaf_ids_.size());
    if (!consecutive) {
      for (std::size_t i = start; i < end; ++i) {
        leaf_ids_.push_back(fine[i].id);
      }
    }

    const std::size_t slot_bytes = brick_edge == 4 ? sizeof(std::uint8_t) : sizeof(std::uint16_t);
    if (count == static_cast<std::size_t>(valid_slots)) {
      header.encoding = Encoding::Full;
    } else if (count * slot_bytes < mask_words * sizeof(std::uint64_t)) {
      header.encoding = Encoding::Sparse;
      if (brick_edge == 4) {
        header.topology_offset = static_cast<std::uint32_t>(sparse_slots4_.size());
        for (std::size_t i = start; i < end; ++i) {
          sparse_slots4_.push_back(static_cast<std::uint8_t>(fine[i].slot));
        }
      } else {
        header.topology_offset = static_cast<std::uint32_t>(sparse_slots8_.size());
        for (std::size_t i = start; i < end; ++i) {
          sparse_slots8_.push_back(static_cast<std::uint16_t>(fine[i].slot));
        }
      }
    } else {
      header.encoding = Encoding::Masked;
      header.topology_offset = static_cast<std::uint32_t>(masks_.size());
      masks_.resize(masks_.size() + mask_words, 0);
      for (std::size_t i = start; i < end; ++i) {
        const int slot = fine[i].slot;
        masks_[header.topology_offset + (slot / 64)] |= 1ull << (slot % 64);
      }
    }
    for (int axis = 0; axis < 3; ++axis) {
      min_brick[axis] = std::min(min_brick[axis], first.brick[axis]);
      max_brick[axis] = std::max(max_brick[axis], first.brick[axis]);
    }
    sparse_directory_.push_back(first.brick);
    headers_.push_back(header);
  }

  if (!sparse_directory_.empty()) {
    // Bound a direct table to occupied bricks and use it only when no larger
    // than sorted keys. Divide before multiplying to support depth-30 grids.
    const auto size = max_brick - min_brick + 1;
    const std::size_t budget = sparse_directory_.size() * sizeof(glm::ivec3) / sizeof(std::uint32_t);
    if (budget / size.x / size.y >= static_cast<std::size_t>(size.z)) {
      directory_min_ = min_brick;
      directory_size_ = size;
      dense_directory_.assign(static_cast<std::size_t>(size.x) * size.y * size.z, kNoBrick);
      for (std::size_t i = 0; i < sparse_directory_.size(); ++i) {
        dense_directory_[dense_offset(sparse_directory_[i] - min_brick, size)] = static_cast<std::uint32_t>(i);
      }
      std::vector<glm::ivec3>().swap(sparse_directory_);
    } else {
      sparse_directory_.shrink_to_fit();
    }
  }
  headers_.shrink_to_fit();
  masks_.shrink_to_fit();
  sparse_slots4_.shrink_to_fit();
  sparse_slots8_.shrink_to_fit();
  leaf_ids_.shrink_to_fit();
}

std::int32_t MaskedBrickIndex::find_leaf_in_brick(const Header& header, int slot) const noexcept {
  int rank = slot;
  if (header.encoding == Encoding::Masked) {
    const auto* mask = masks_.data() + header.topology_offset;
    const int word = slot / 64;
    const std::uint64_t bit = 1ull << (slot % 64);
    if ((mask[word] & bit) == 0) {
      return -1;
    }
    rank = std::popcount(mask[word] & (bit - 1));
    for (int i = 0; i < word; ++i) {
      rank += std::popcount(mask[i]);
    }
  } else if (header.encoding == Encoding::Sparse) {
    rank = brick_shift_ == 2
        ? find_sparse_slot(sparse_slots4_, header.topology_offset, header.count, slot)
        : find_sparse_slot(sparse_slots8_, header.topology_offset, header.count, slot);
    if (rank < 0) {
      return -1;
    }
  }
  return static_cast<std::int32_t>(header.explicit_ids
      ? leaf_ids_[header.leaf_base + rank]
      : header.leaf_base + rank);
}

std::int32_t MaskedBrickIndex::query_valid_voxel(glm::ivec3 voxel, bool return_payload) const noexcept {
  std::int32_t leaf = -1;
  if (!headers_.empty()) {
    const glm::ivec3 brick = brick_coord(voxel, brick_shift_);
    std::uint32_t index = kNoBrick;
    if (!dense_directory_.empty()) {
      const auto local = brick - directory_min_;
      if (in_grid(local, directory_size_)) {
        index = dense_directory_[dense_offset(local, directory_size_)];
      }
    } else {
      const auto it = std::lower_bound(sparse_directory_.begin(), sparse_directory_.end(), brick, coord_less);
      if (it != sparse_directory_.end() && *it == brick) {
        index = static_cast<std::uint32_t>(it - sparse_directory_.begin());
      }
    }
    if (index != kNoBrick) {
      leaf = find_leaf_in_brick(headers_[index], local_slot(voxel, brick_shift_));
    }
  }
  if (fallback_ && leaf < 0) {
    return detail::query_voxel_in_tree(*fallback_, voxel, QueryOptions{return_payload});
  }
  if (!return_payload || leaf < 0) {
    return leaf;
  }
  const auto& payload_indices = fallback_ ? fallback_->leaf_payload_indices() : remap_;
  return payload_indices.empty() ? leaf : static_cast<std::int32_t>(payload_indices[leaf]);
}

std::int32_t MaskedBrickIndex::query_voxel(glm::ivec3 voxel, bool return_payload_index) const noexcept {
  if (!in_grid(voxel, glm::ivec3{resolution_})) {
    return -1;
  }
  return query_valid_voxel(voxel, return_payload_index);
}

std::int32_t MaskedBrickIndex::query_point(const glm::vec3& point, bool return_payload_index) const noexcept {
  if (!detail::contains_point(bounds_, point)) {
    return -1;
  }
  const auto voxel = detail::point_to_voxel_coord(bounds_, point, resolution_);
  // A point just below max can round to resolution. Tree descent reads only
  // max_depth low bits, so use the same coordinate before indexing the directory.
  return query_valid_voxel(voxel & (resolution_ - 1), return_payload_index);
}

std::vector<std::int32_t> MaskedBrickIndex::query_points(
    const std::vector<glm::vec3>& points, bool return_payload_indices) const {
  std::vector<std::int32_t> results;
  results.reserve(points.size());
  for (const auto& point : points) {
    results.push_back(query_point(point, return_payload_indices));
  }
  return results;
}

MaskedBrickStats MaskedBrickIndex::stats() const noexcept {
  MaskedBrickStats stats;
  stats.indexed_leaves = indexed_leaves_;
  stats.fallback_leaves = fallback_leaves_;
  stats.fallback_voxels = fallback_voxels_;
  stats.object_bytes = sizeof(*this);
  stats.directory_bytes = bytes(dense_directory_) + bytes(sparse_directory_);
  stats.header_bytes = bytes(headers_);
  stats.mask_bytes = bytes(masks_);
  stats.sparse_slot_bytes = bytes(sparse_slots4_) + bytes(sparse_slots8_);
  stats.leaf_id_bytes = bytes(leaf_ids_);
  stats.payload_bytes = bytes(remap_);
  stats.dense_directory = !dense_directory_.empty();
  if (stats.dense_directory) {
    stats.directory_empty_slots = dense_directory_.size() - headers_.size();
  }
  for (const auto& header : headers_) {
    stats.full_bricks += header.encoding == Encoding::Full;
    stats.masked_bricks += header.encoding == Encoding::Masked;
    stats.sparse_bricks += header.encoding == Encoding::Sparse;
  }
  if (fallback_) {
    stats.retained_tree_bytes = sizeof(Octree) + bytes(fallback_->nodes()) + bytes(fallback_->wide_nodes()) +
        bytes(fallback_->leaf_payload_indices()) + bytes(fallback_->leaf_specs());
  }
  return stats;
}

}  // namespace svo
