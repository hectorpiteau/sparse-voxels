#pragma once

#include "NanoVdbView.hpp"

#include <nanovdb/GridHandle.h>

namespace svo::experimental {

using IndexGrid = nanovdb::NanoGrid<nanovdb::ValueOnIndex>;

struct LeafMapping {
  std::int32_t leaf;
  std::int32_t row;
};

struct PointTransform {
  glm::vec3 minimum;
  glm::vec3 maximum;
  glm::vec3 extent;
  int resolution;

  SVO_HOST_DEVICE bool contains(const glm::vec3& point) const noexcept {
    return point.x >= minimum.x && point.y >= minimum.y && point.z >= minimum.z &&
        point.x < maximum.x && point.y < maximum.y && point.z < maximum.z;
  }

  SVO_HOST_DEVICE nanovdb::Coord coord(const glm::vec3& point) const noexcept {
    const float scale = static_cast<float>(resolution);
    // Coordinates are nonnegative so truncation equals floor. Near the root maximum,
    // a rounded-up coordinate wraps because native traversal reads only the low bits.
    const int mask = resolution - 1;
    return nanovdb::Coord{
        static_cast<int>(((point.x - minimum.x) / extent.x) * scale) & mask,
        static_cast<int>(((point.y - minimum.y) / extent.y) * scale) & mask,
        static_cast<int>(((point.z - minimum.z) / extent.z) * scale) & mask};
  }
};

SVO_HOST_DEVICE inline nanovdb::Coord at_depth(const nanovdb::Coord& coord, int shift) {
  return nanovdb::Coord{coord[0] >> shift, coord[1] >> shift, coord[2] >> shift};
}

struct NanoVdbView::Impl {
  struct Level {
    nanovdb::GridHandle<nanovdb::HostBuffer> handle;
    std::vector<LeafMapping> mapping;
    int shift;
  };

  explicit Impl(const Octree& tree);
  PointTransform transform;
  std::vector<Level> levels;
};

}  // namespace svo::experimental
