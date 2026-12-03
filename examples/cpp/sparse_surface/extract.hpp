#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include <glm/ext/vector_double3.hpp>
#include <svo/Serialization.hpp>

namespace sparse_surface {

enum class Search { Sparse, Dense };

struct RadialField {
  int resolution = 64;
  glm::dvec3 min_bound{-1.7, -1.1, -1.5};
  glm::dvec3 max_bound{2.3, 1.9, 2.1};
  glm::dvec3 center{0.19, 0.31, 0.23};
  double radius = 0.59;
  double half_thickness = 0.0;
  double isovalue = 0.0;
};

struct Mesh {
  std::vector<glm::dvec3> vertices;
  std::vector<std::array<std::uint32_t, 3>> triangles;
  std::uint64_t samples = 0;
  std::uint64_t cells = 0;
  std::uint64_t pruned_blocks = 0;
  std::uint64_t mixed_depth_cells = 0;
};

Mesh extract_radial(const RadialField& field, Search search);
Mesh extract_density(const svo::SerializedScene& scene, std::string_view array_name,
                     double isovalue, double background, Search search);

}  // namespace sparse_surface
