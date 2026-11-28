#pragma once

#include <cmath>

#include <svo/Octree.hpp>

namespace svo::detail {

inline bool contains_point(const RootBounds& bounds, const glm::vec3& point) noexcept {
  return point.x >= bounds[0].x && point.y >= bounds[0].y && point.z >= bounds[0].z &&
      point.x < bounds[1].x && point.y < bounds[1].y && point.z < bounds[1].z;
}

inline glm::ivec3 point_to_voxel_coord(
    const RootBounds& bounds, const glm::vec3& point, std::uint32_t resolution) noexcept {
  const glm::vec3 extent = bounds[1] - bounds[0];
  const glm::vec3 normalized = (point - bounds[0]) / extent;
  const float scale = static_cast<float>(resolution);
  return {
      static_cast<int>(std::floor(normalized.x * scale)),
      static_cast<int>(std::floor(normalized.y * scale)),
      static_cast<int>(std::floor(normalized.z * scale))};
}

std::int32_t query_voxel_in_tree(
    const Octree& octree, const glm::ivec3& voxel, const QueryOptions& options) noexcept;

}  // namespace svo::detail
