#include "NanoVdbViewInternal.hpp"

#include <svo/Error.hpp>

#include <nanovdb/tools/CreateNanoGrid.h>

#include <bit>
#include <cmath>
#include <limits>

namespace svo::experimental {
namespace {

struct Leaf {
  nanovdb::Coord coordinate;
  std::int32_t id;
};

using DepthBuckets = std::vector<std::vector<Leaf>>;

template <typename Descriptor, int Bits>
void collect_leaves(const std::vector<Descriptor>& nodes, std::size_t node_index,
                    const nanovdb::Coord& coordinate, int depth, DepthBuckets& leaves,
                    std::vector<bool>& seen_nodes, std::vector<bool>& seen_leaves) {
  if (depth + Bits >= static_cast<int>(leaves.size()) || seen_nodes[node_index]) {
    throw ValidationError("NanoVDB view expected an acyclic tree within max_depth");
  }
  seen_nodes[node_index] = true;
  const auto node = nodes[node_index];
  std::uint64_t mask = node.child_mask();
  std::size_t child_id = node.child_base();
  std::size_t leaf_id = node.payload_base();
  constexpr unsigned axis_mask = (1u << Bits) - 1u;
  while (mask != 0) {
    const unsigned slot = std::countr_zero(mask);
    const auto child = nanovdb::Coord{
        (coordinate[0] << Bits) + static_cast<int>(slot & axis_mask),
        (coordinate[1] << Bits) + static_cast<int>((slot >> Bits) & axis_mask),
        (coordinate[2] << Bits) + static_cast<int>(slot >> (2 * Bits))};
    const auto bit = std::uint64_t{1} << slot;
    if ((node.leaf_mask() & bit) != 0) {
      if (seen_leaves[leaf_id]) throw ValidationError("NanoVDB view found a duplicate leaf ID");
      seen_leaves[leaf_id] = true;
      leaves[depth + Bits].push_back({child, static_cast<std::int32_t>(leaf_id++)});
    } else {
      collect_leaves<Descriptor, Bits>(
          nodes, child_id++, child, depth + Bits, leaves, seen_nodes, seen_leaves);
    }
    mask &= mask - 1;
  }
}

DepthBuckets collect_leaves(const Octree& tree) {
  DepthBuckets leaves(tree.max_depth() + 1);
  if (tree.num_leaves() == 0) return leaves;

  if (tree.max_depth() == 0) {
    if (tree.num_leaves() != 1) throw ValidationError("expected a single NanoVDB root leaf");
    leaves[0].push_back({nanovdb::Coord(0), 0});
    return leaves;
  }

  std::vector<bool> seen_nodes(tree.num_nodes());
  std::vector<bool> seen_leaves(tree.num_leaves());
  if (tree.branching() == BranchingMode::Wide4) {
    collect_leaves<WideNodeDescriptor, 2>(
        tree.wide_nodes(), 0, nanovdb::Coord(0), 0, leaves, seen_nodes, seen_leaves);
  } else {
    collect_leaves<NodeDescriptor, 1>(
        tree.nodes(), 0, nanovdb::Coord(0), 0, leaves, seen_nodes, seen_leaves);
  }
  for (bool seen : seen_leaves) {
    if (!seen) throw ValidationError("NanoVDB view found an unreachable leaf ID");
  }
  return leaves;
}

}  // namespace

NanoVdbView::Impl::Impl(const Octree& tree) {
  tree.validate();
  if (tree.max_depth() > 30 || tree.num_leaves() > std::numeric_limits<std::int32_t>::max()) {
    throw ValidationError("NanoVDB view requires max_depth <= 30 and signed 32-bit leaf IDs");
  }
  const auto& minimum = tree.root_bounds()[0];
  const auto& maximum = tree.root_bounds()[1];
  transform = {minimum, maximum, maximum - minimum, 1 << tree.max_depth()};
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(transform.extent[axis]) || transform.extent[axis] < std::numeric_limits<float>::min()) {
      throw ValidationError("NanoVDB view requires finite, normal root extents");
    }
  }

  using SourceGrid = nanovdb::tools::build::Grid<nanovdb::ValueMask>;
  const auto leaves = collect_leaves(tree);
  for (int depth = tree.max_depth(); depth >= 0; --depth) {
    const auto& entries = leaves[depth];
    if (entries.empty()) continue;

    SourceGrid source(false, "svo-depth-" + std::to_string(depth));
    const double resolution = static_cast<double>(1 << depth);
    double matrix[3][3]{};
    double inverse[3][3]{};
    nanovdb::Vec3d origin;
    for (int axis = 0; axis < 3; ++axis) {
      const double width = (static_cast<double>(maximum[axis]) - minimum[axis]) / resolution;
      matrix[axis][axis] = width;
      inverse[axis][axis] = 1.0 / width;
      origin[axis] = minimum[axis] + 0.5 * width;
    }
    source.mMap.set(matrix, inverse, origin);

    auto builder = source.getAccessor();
    for (const auto& entry : entries) builder.setValue(entry.coordinate, true);

    auto handle = nanovdb::tools::createNanoGrid<SourceGrid, nanovdb::ValueOnIndex>(
        source, /*channels=*/0, /*includeStats=*/false, /*includeTiles=*/false);
    const auto* grid = handle.grid<nanovdb::ValueOnIndex>();
    if (grid == nullptr || grid->activeVoxelCount() != entries.size() ||
        grid->valueCount() != entries.size() + 1) {
      throw ValidationError("unexpected NanoVDB active index count");
    }

    std::vector<LeafMapping> mapping(grid->valueCount(), {-1, -1});
    auto accessor = grid->getAccessor();
    for (const auto& entry : entries) {
      const auto index = accessor.getValue(entry.coordinate);
      if (index == 0 || index >= mapping.size() || mapping[index].leaf != -1) {
        throw ValidationError("invalid or duplicate NanoVDB active index");
      }
      mapping[index] = {entry.id, static_cast<std::int32_t>(tree.leaf_payload_indices()[entry.id])};
    }
    levels.push_back({std::move(handle), std::move(mapping), tree.max_depth() - depth});
  }
}

NanoVdbView::NanoVdbView(const Octree& tree) : impl_(std::make_unique<Impl>(tree)) {}
NanoVdbView::~NanoVdbView() = default;

NanoVdbStorage NanoVdbView::storage() const noexcept {
  NanoVdbStorage storage;
  storage.grids = impl_->levels.size();
  for (const auto& level : impl_->levels) {
    storage.active_voxels += level.mapping.size() - 1;
    storage.grid_bytes += level.handle.bufferSize();
    storage.mapping_bytes += level.mapping.size() * sizeof(LeafMapping);
  }
  return storage;
}

std::vector<std::int32_t> NanoVdbView::query(
    std::span<const glm::vec3> points, bool return_payload_indices) const {
  std::vector<IndexGrid::AccessorType> accessors;
  accessors.reserve(impl_->levels.size());
  for (const auto& level : impl_->levels) {
    accessors.push_back(level.handle.grid<nanovdb::ValueOnIndex>()->getAccessor());
  }

  std::vector<std::int32_t> results;
  results.reserve(points.size());
  for (const auto& point : points) {
    LeafMapping hit{-1, -1};
    if (impl_->transform.contains(point)) {
      const auto coord = impl_->transform.coord(point);
      for (std::size_t i = 0; i < accessors.size(); ++i) {
        const auto& level = impl_->levels[i];
        const auto index = accessors[i].getValue(at_depth(coord, level.shift));
        if (index != 0) {
          hit = level.mapping[index];
          break;
        }
      }
    }
    results.push_back(return_payload_indices ? hit.row : hit.leaf);
  }
  return results;
}

}  // namespace svo::experimental
