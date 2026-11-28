#include <svo/MaskedBricks.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include <svo/Error.hpp>
#include <svo/Query.hpp>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

glm::vec3 world_point(const svo::RootBounds& bounds, const glm::vec3& grid, int size) {
  return bounds[0] + grid / static_cast<float>(size) * (bounds[1] - bounds[0]);
}

void check_grid(const std::shared_ptr<const svo::Octree>& tree, int edge) {
  const svo::MaskedBrickIndex index(tree, edge);
  const int size = 1 << tree->max_depth();
  const auto& bounds = tree->root_bounds();
  std::vector<glm::vec3> points;
  std::vector<glm::ivec3> voxels;
  for (int z = 0; z < size; ++z) {
    for (int y = 0; y < size; ++y) {
      for (int x = 0; x < size; ++x) {
        const glm::ivec3 voxel{x, y, z};
        voxels.push_back(voxel);
        points.push_back(world_point(bounds, glm::vec3(voxel) + 0.5f, size));
      }
    }
  }
  for (int x = 0; x <= size; ++x) {
    for (int y = 0; y <= size; ++y) {
      for (int z = 0; z <= size; ++z) {
        const auto point = world_point(bounds, glm::vec3{x, y, z}, size);
        points.push_back(point);
        points.emplace_back(std::nextafter(point.x, -std::numeric_limits<float>::infinity()),
                            point.y, point.z);
      }
    }
  }
  points.emplace_back(std::numeric_limits<float>::quiet_NaN(), bounds[0].y, bounds[0].z);
  points.emplace_back(std::numeric_limits<float>::infinity(), bounds[0].y, bounds[0].z);
  points.emplace_back(bounds[1].x + 1.0f, bounds[0].y, bounds[0].z);

  const auto ids = svo::query_points(*tree, points);
  const auto payloads = svo::query_payload_indices(*tree, points);
  require(index.query_points(points) == ids, "world lookup changed leaf identity or boundaries");
  require(index.query_points(points, true) == payloads, "world lookup changed the payload remap");
  for (std::size_t i = 0; i < voxels.size(); ++i) {
    require(index.query_voxel(voxels[i]) == ids[i], "integer lookup changed leaf identity");
    require(index.query_voxel(voxels[i], true) == payloads[i], "integer lookup changed payload");
  }
  require(index.query_voxel({-1, 0, 0}) == -1, "negative voxel must miss");
  require(index.query_voxel({0, size, 0}) == -1, "voxel at exclusive upper bound must miss");
  require(index.query_voxel({0, 0, INT32_MAX}) == -1, "huge coordinate must miss");
}

void check_encodings_and_wide4() {
  svo::BuildOptions options;
  options.max_depth = 5;
  options.root_bounds = {glm::vec3{-8, -1, 4}, glm::vec3{8, 3, 36}};
  std::vector<glm::ivec3> coords{{31, 31, 31}, {29, 31, 31}};
  std::vector<std::uint32_t> payloads{INT32_MAX, 2};
  for (int z = 0; z < 8; ++z) {
    for (int y = 0; y < 8; ++y) {
      for (int x = 0; x < 16; ++x) {
        if (x >= 8 && (x + y + z) % 3 == 0) {
          continue;
        }
        coords.emplace_back(x, y, z);
        payloads.push_back((coords.size() % 7) + 100);
      }
    }
  }
  const auto tree = std::make_shared<svo::Octree>(svo::Octree::from_voxels_cpu(coords, payloads, options));
  for (const int edge : {4, 8}) {
    check_grid(tree, edge);
    const auto stats = svo::MaskedBrickIndex(tree, edge).stats();
    require(stats.full_bricks > 0 && stats.masked_bricks > 0 && stats.sparse_bricks > 0,
            "fixture should exercise full, mask, and sparse encodings");
    require(stats.indexed_leaves == coords.size() && stats.fallback_leaves == 0,
            "all uniform leaves should be indexed");
    require(stats.payload_bytes >= coords.size() * sizeof(std::uint32_t), "remap must be counted");
  }

  options.max_depth = 4;
  options.branching = svo::BranchingMode::Wide4;
  coords.erase(coords.begin(), coords.begin() + 2);
  payloads.erase(payloads.begin(), payloads.begin() + 2);
  const auto wide = std::make_shared<svo::Octree>(svo::Octree::from_voxels_cpu(coords, payloads, options));
  require(wide->leaf_specs().empty(), "fixture should exercise descriptor-only conversion");
  check_grid(wide, 4);
  check_grid(wide, 8);
  require(svo::MaskedBrickIndex(wide, 8).stats().leaf_id_bytes > 0,
          "Wide4 must preserve IDs that diverge from local Morton rank");
}

void check_mixed_empty_and_small() {
  svo::BuildOptions options;
  options.max_depth = 4;
  const auto mixed = std::make_shared<svo::Octree>(svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 1, 42}, {{8, 8, 8}, 2, 7}, {{12, 12, 12}, 4, 42}, {{15, 15, 15}, 4, 0}},
      options));
  for (const int edge : {4, 8}) {
    check_grid(mixed, edge);
    const auto stats = svo::MaskedBrickIndex(mixed, edge).stats();
    require(stats.fallback_leaves == 2 && stats.indexed_leaves == 2, "only finest leaves go in bricks");
    require(stats.fallback_voxels == 576, "coarse coverage must count avoided fine slots");
  }
  for (int depth = 0; depth <= 2; ++depth) {
    options.max_depth = depth;
    const auto empty = std::make_shared<svo::Octree>(svo::Octree::from_voxels_cpu({}, options));
    const auto leaf = std::make_shared<svo::Octree>(svo::Octree::from_voxels_cpu({{0, 0, 0}}, options));
    check_grid(empty, 8);
    check_grid(leaf, 8);
  }
}

void check_bounded_directory_and_ownership() {
  svo::BuildOptions options;
  options.max_depth = 10;
  auto uniform = std::make_shared<svo::Octree>(svo::Octree::from_voxels_cpu(
      {{512, 20, 100}, {516, 20, 100}}, {9, 9}, options));
  std::weak_ptr<const svo::Octree> uniform_lifetime = uniform;
  const svo::MaskedBrickIndex bricks(uniform, 4);
  require(bricks.stats().dense_directory && bricks.stats().directory_bytes == 8,
          "direct directory should span only the occupied 2x1x1 region");
  uniform.reset();
  require(uniform_lifetime.expired(), "uniform index must release the source tree");
  require(bricks.query_voxel({516, 20, 100}, true) == 9, "uniform payload survives source release");
  require(bricks.query_voxel({508, 20, 100}) == -1, "below the directory bounds must miss");
  require(bricks.query_voxel({516, 24, 100}) == -1, "above the directory bounds must miss");

  auto mixed = std::make_shared<svo::Octree>(svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 1, 18}, {{512, 20, 100}, 10, 18}}, options));
  std::weak_ptr<const svo::Octree> mixed_lifetime = mixed;
  const svo::MaskedBrickIndex mixed_bricks(mixed, 8);
  mixed.reset();
  require(!mixed_lifetime.expired() && mixed_bricks.stats().retained_tree_bytes != 0,
          "mixed index must retain its original tree");
  require(mixed_bricks.query_voxel({508, 20, 100}, true) == 18, "directory miss must find coarse leaf");
}

void check_large_range_and_rejection() {
  svo::BuildOptions options;
  options.max_depth = 30;
  constexpr int end = (1 << 30) - 1;
  const auto tree = std::make_shared<svo::Octree>(
      svo::Octree::from_voxels_cpu({{0, 0, 0}, {end, 0, end}, {end, end, end}}, {21, 7, 21}, options));
  for (const int edge : {4, 8}) {
    const svo::MaskedBrickIndex index(tree, edge);
    require(index.query_voxel({end, 0, end}, true) == 7, "large directory keys must remain distinct");
    require(index.query_voxel({end, end, end}, true) == 21, "high local slot must remain queryable");
    require(index.query_voxel({end - 1, end, end}) == -1, "large sparse key must preserve misses");
    require(index.query_voxel({end + 1, end, end}) == -1, "large out-of-range input must miss");
  }

  for (const int invalid_edge : {-4, 0, 2, 16}) {
    bool rejected = false;
    try {
      const svo::MaskedBrickIndex index(tree, invalid_edge);
    } catch (const svo::ValidationError&) {
      rejected = true;
    }
    require(rejected, "invalid brick size must be rejected");
  }
  const auto oversized = std::make_shared<svo::Octree>(
      1, svo::Device::CPU, svo::default_root_bounds(),
      std::vector{svo::NodeDescriptor::pack(1, 1, 0, 0)}, std::vector<std::uint32_t>{UINT32_MAX});
  bool rejected = false;
  try {
    const svo::MaskedBrickIndex index(oversized, 4);
  } catch (const svo::ValidationError&) {
    rejected = true;
  }
  require(rejected, "unsigned payload that cannot be returned as int32 must be rejected");
}

}  // namespace

int main() {
  check_encodings_and_wide4();
  check_mixed_empty_and_small();
  check_bounded_directory_and_ownership();
  check_large_range_and_rejection();
}
