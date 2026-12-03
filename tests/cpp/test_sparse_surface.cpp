#include "extract.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <glm/geometric.hpp>
#include <svo/Error.hpp>

namespace {

using sparse_surface::Mesh;
using sparse_surface::Search;
using Point = std::array<double, 3>;
using Face = std::array<Point, 3>;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<Face> faces(const Mesh& mesh) {
  std::vector<Face> result;
  for (const auto& triangle : mesh.triangles) {
    Face face;
    for (int i = 0; i < 3; ++i) {
      const auto& v = mesh.vertices.at(triangle[i]);
      face[i] = {v.x, v.y, v.z};
    }
    std::rotate(face.begin(), std::min_element(face.begin(), face.end()), face.end());
    result.push_back(face);
  }
  std::sort(result.begin(), result.end());
  return result;
}

std::vector<double> check_closed(const Mesh& mesh) {
  require(!mesh.triangles.empty(), "expected a nonempty mesh");
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::pair<int, int>> edges;
  std::vector<std::map<std::uint32_t, std::vector<std::uint32_t>>> links(mesh.vertices.size());
  std::vector<std::uint32_t> parent(mesh.vertices.size());
  std::iota(parent.begin(), parent.end(), 0);
  const auto root = [&](std::uint32_t index) {
    while (parent[index] != index) {
      index = parent[index] = parent[parent[index]];
    }
    return index;
  };

  for (const auto& t : mesh.triangles) {
    const auto a = mesh.vertices.at(t[0]);
    const auto b = mesh.vertices.at(t[1]);
    const auto c = mesh.vertices.at(t[2]);
    require(glm::length(glm::cross(b - a, c - a)) > 0.0, "degenerate face");
    parent[root(t[1])] = root(t[0]);
    parent[root(t[2])] = root(t[0]);
    for (int i = 0; i < 3; ++i) {
      const auto u = t[i];
      const auto v = t[(i + 1) % 3];
      const auto w = t[(i + 2) % 3];
      auto& [count, orientation] = edges[std::minmax(u, v)];
      ++count;
      orientation += u < v ? 1 : -1;
      links[u][v].push_back(w);
      links[u][w].push_back(v);
    }
  }

  for (const auto& [edge, uses] : edges) {
    require(uses == std::pair{2, 0}, "cracked, nonmanifold, or inconsistently wound edge");
  }
  for (const auto& link : links) {
    require(!link.empty(), "unused mesh vertex");
    std::set<std::uint32_t> visited;
    auto previous = std::numeric_limits<std::uint32_t>::max();
    auto current = link.begin()->first;
    while (visited.insert(current).second) {
      const auto& adjacent = link.at(current);
      require(adjacent.size() == 2 && adjacent[0] != adjacent[1], "nonmanifold vertex link");
      const auto next = adjacent[0] == previous ? adjacent[1] : adjacent[0];
      previous = current;
      current = next;
    }
    require(current == link.begin()->first && visited.size() == link.size(), "split vertex link");
  }

  std::map<std::uint32_t, double> volumes;
  for (const auto& t : mesh.triangles) {
    volumes[root(t[0])] += glm::dot(mesh.vertices[t[0]],
                                  glm::cross(mesh.vertices[t[1]], mesh.vertices[t[2]])) / 6.0;
  }
  std::vector<double> result;
  for (const auto& [component, volume] : volumes) {
    result.push_back(volume);
  }
  std::sort(result.begin(), result.end());
  return result;
}

// Intersect deterministic rays from the center to test the reverse distance
// from each analytic surface to the mesh along those directions.
void check_radial_coverage(const Mesh& mesh, const sparse_surface::RadialField& field, double limit) {
  constexpr int directions = 257;
  const double half_width = field.half_thickness + field.isovalue;
  const std::array radii{
      field.radius - half_width,
      field.radius + (field.half_thickness > 0.0 ? half_width : field.isovalue)};
  for (int i = 0; i < directions; ++i) {
    const double z = 1.0 - 2.0 * (i + 0.5) / directions;
    const double angle = std::numbers::pi * (3.0 - std::sqrt(5.0)) * i;
    const double xy = std::sqrt(1.0 - z * z);
    const glm::dvec3 direction{xy * std::cos(angle), xy * std::sin(angle), z};
    std::array errors{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    for (const auto& triangle : mesh.triangles) {
      const auto a = mesh.vertices[triangle[0]];
      const auto ab = mesh.vertices[triangle[1]] - a;
      const auto ac = mesh.vertices[triangle[2]] - a;
      const auto perpendicular = glm::cross(direction, ac);
      const double determinant = glm::dot(ab, perpendicular);
      if (std::abs(determinant) < 1e-15) {
        continue;
      }
      const auto offset = field.center - a;
      const double u = glm::dot(offset, perpendicular) / determinant;
      const auto cross = glm::cross(offset, ab);
      const double v = glm::dot(direction, cross) / determinant;
      const double distance = glm::dot(ac, cross) / determinant;
      if (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && distance > 0.0) {
        for (int surface = 0; surface < 2; ++surface) {
          errors[surface] = std::min(errors[surface], std::abs(distance - radii[surface]));
        }
      }
    }
    require(errors[1] <= limit && (field.half_thickness == 0.0 || errors[0] <= limit),
            "analytic surface has no mesh crossing within one finest cell");
  }
}

void check_radial(double thickness, double iso) {
  sparse_surface::RadialField field;
  field.half_thickness = thickness;
  field.isovalue = iso;
  const auto dense = sparse_surface::extract_radial(field, Search::Dense);
  const auto sparse = sparse_surface::extract_radial(field, Search::Sparse);
  require(faces(dense) == faces(sparse), "sparse/dense analytic triangles differ");
  require(sparse.cells < dense.cells / 4 && sparse.pruned_blocks > 0,
          "analytic path must prune the bounded volume");
  const auto volumes = check_closed(sparse);
  require(volumes.size() == (thickness > 0.0 ? 2u : 1u), "incorrect component count");
  require(volumes.back() > 0.0 && (thickness == 0.0 || volumes.front() < 0.0),
          "incorrect sphere or shell component orientation");
  const glm::dvec3 step = (field.max_bound - field.min_bound) / double(field.resolution);
  const double limit = std::min({step.x, step.y, step.z});
  const auto error = [&](const glm::dvec3& point) {
    const double delta = glm::length(point - field.center) - field.radius;
    return std::abs((thickness > 0.0 ? std::abs(delta) - thickness : delta) - iso);
  };
  for (const auto& t : sparse.triangles) {
    const auto a = sparse.vertices[t[0]];
    const auto b = sparse.vertices[t[1]];
    const auto c = sparse.vertices[t[2]];
    for (const auto& point : {a, b, c, (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0,
                              (a + b + c) / 3.0}) {
      require(error(point) <= limit, "surface error exceeds one finest cell");
    }
  }
  check_radial_coverage(sparse, field, limit);
}

void check_radial_range() {
  for (const double scale : {1e-200, 1e200}) {
    sparse_surface::RadialField field;
    field.min_bound = glm::dvec3(-2.0 * scale);
    field.max_bound = glm::dvec3(2.0 * scale);
    field.center = glm::dvec3(0);
    field.radius = 1.01 * scale;
    field.resolution = 16;
    const auto dense = sparse_surface::extract_radial(field, Search::Dense);
    auto sparse = sparse_surface::extract_radial(field, Search::Sparse);
    require(faces(dense) == faces(sparse), "sparse/dense radial range triangles differ");
    require(sparse.cells < dense.cells / 2, "radial pruning must scale with the field");
    for (auto& vertex : sparse.vertices) {
      vertex /= scale;
    }
    const auto volumes = check_closed(sparse);
    require(volumes.size() == 1 && volumes.front() > 0.0, "expected a closed radial surface at either scale");
  }
}

svo::SerializedScene density_fixture(svo::BranchingMode branching) {
  svo::BuildOptions options;
  options.max_depth = 4;
  options.branching = branching;
  options.root_bounds = {glm::vec3{2, -4, 10}, glm::vec3{6, 4, 26}};
  const std::vector<svo::LeafSpec> leaves{
      {{4, 4, 4}, 2, 3}, {{8, 4, 4}, 3, 1}, {{8, 6, 4}, 4, 1}, {{10, 4, 4}, 4, 0}};
  constexpr auto coarse = std::uint64_t{1} << 21;  // [4,8) on each axis
  constexpr auto internal = std::uint64_t{1} << 22;  // starts at (8,4,4)
  constexpr auto fine = (std::uint64_t{1} << 0) | (std::uint64_t{1} << 8) | (std::uint64_t{1} << 63);
  // The voxel builder emits only finest leaves for Wide4. Exercise mixed-depth
  // V1 descriptors directly, including the last bit of the 64-child mask.
  auto tree = branching == svo::BranchingMode::Wide4
      ? svo::Octree(4, svo::Device::CPU, options.root_bounds, branching, {},
                    {svo::WideNodeDescriptor::pack(coarse | internal, coarse, 1, 0),
                     svo::WideNodeDescriptor::pack(fine, fine, 0, 1)},
                    {3, 1, 1, 0})
      : svo::Octree::from_leaf_specs_cpu(leaves, options);
  const float values[] = {0.5f, 0.875f, 0.0f, 1.0f};
  svo::SerializedArray density{"sigma", svo::SerializedArrayDType::Float32, {4, 1}, {}};
  density.data.resize(sizeof(values));
  std::memcpy(density.data.data(), values, sizeof(values));
  return {std::move(tree), {std::move(density)}};
}

void check_density(const svo::SerializedScene& scene) {
  const auto sparse = sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, Search::Sparse);
  const auto dense = sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, Search::Dense);
  require(faces(sparse) == faces(dense), "sparse/dense density triangles differ");
  require(sparse.mixed_depth_cells > 0, "fixture did not cross mixed-depth cells");
  require(sparse.cells < dense.cells, "density path scanned the full bounded volume");
  const auto volumes = check_closed(sparse);
  require(volumes.size() == 1 && volumes.front() > 0.0, "expected one outward density component");
  const auto minimum = [](const Mesh& mesh, int axis) {
    const auto found = std::min_element(mesh.vertices.begin(), mesh.vertices.end(),
                                       [axis](const auto& a, const auto& b) { return a[axis] < b[axis]; });
    return (*found)[axis];
  };
  require(minimum(sparse, 0) == 3.0 && minimum(sparse, 1) == -2.0 && minimum(sparse, 2) == 14.0,
          "density samples or anisotropic transform misplaced a half-value crossing");
  const auto raised = sparse_surface::extract_density(scene, "sigma", 0.75, 0.0, Search::Sparse);
  require(minimum(raised, 0) == 3.0625, "raising isovalue must move the surface inward");
  const auto background = sparse_surface::extract_density(scene, "sigma", 0.5, 0.25, Search::Sparse);
  require(std::abs(minimum(background, 0) - (2.0 + (3.5 + 1.0 / 3.0) * 0.25)) < 1e-12,
          "unallocated samples must use the explicit background");
  const auto empty = sparse_surface::extract_density(scene, "sigma", 1.0, 0.0, Search::Sparse);
  require(empty.vertices.empty() && empty.triangles.empty(), "equal to isovalue must count as outside");
  try {
    (void)sparse_surface::extract_density(scene, "sigma", 0.5, 0.5, Search::Sparse);
    require(false, "background at isovalue should be rejected");
  } catch (const svo::ValidationError&) {
  }
}

void check_padding() {
  svo::BuildOptions options;
  const float value = 1.0f;
  svo::SerializedArray sigma{"sigma", svo::SerializedArrayDType::Float32, {1}, {}};
  sigma.data.resize(sizeof(value));
  std::memcpy(sigma.data.data(), &value, sizeof(value));
  const svo::SerializedScene scene{
      svo::Octree::from_voxels_cpu({{0, 0, 0}}, options), {std::move(sigma)}};
  const auto mesh = sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, Search::Sparse);
  require(check_closed(mesh).size() == 1, "background padding should close a root leaf");
  require(faces(mesh) == faces(sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, Search::Dense)),
          "sparse/dense root padding differs");
  for (const auto& v : mesh.vertices) {
    require(v.x >= 0 && v.x <= 1 && v.y >= 0 && v.y <= 1 && v.z >= 0 && v.z <= 1,
            "root background should intersect at or inside the world bounds for this threshold");
  }
}

void check_density_grid_precision() {
  auto scene = density_fixture(svo::BranchingMode::Octree8);
  svo::BuildOptions options;
  options.max_depth = 30;
  options.root_bounds = {glm::vec3{1, 0, 0}, glm::vec3{std::nextafter(1.0f, 2.0f), 1, 1}};
  scene.tree = svo::Octree::from_voxels_cpu({{0, 0, 0}}, {3}, options);
  try {
    (void)sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, Search::Sparse);
    require(false, "indistinguishable world-space samples should be rejected");
  } catch (const svo::ValidationError&) {
  }

  options = {};
  options.max_depth = 3;
  scene.tree = svo::Octree::from_voxels_cpu({{4, 4, 4}}, {3}, options);
  for (Search search : {Search::Sparse, Search::Dense}) {
    try {
      (void)sparse_surface::extract_density(scene, "sigma", std::nextafter(1.0, 0.0), 0.0, search);
      require(false, "indistinguishable surface crossings should be rejected");
    } catch (const svo::ValidationError&) {
    }
  }
}

void check_shared_descriptors() {
  auto scene = density_fixture(svo::BranchingMode::Octree8);
  scene.tree = svo::Octree(
      3, svo::Device::CPU, svo::default_root_bounds(),
      {svo::NodeDescriptor::pack(3, 0, 1, 0), svo::NodeDescriptor::pack(1, 0, 3, 0),
       svo::NodeDescriptor::pack(1, 0, 3, 0), svo::NodeDescriptor::pack(1, 1, 0, 0)},
      {0});
  for (Search search : {Search::Sparse, Search::Dense}) {
    try {
      (void)sparse_surface::extract_density(scene, "sigma", 0.5, 0.0, search);
      require(false, "shared internal descriptors should be rejected");
    } catch (const svo::ValidationError&) {
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--write-fixture") {
      svo::save_svo(argv[2], density_fixture(svo::BranchingMode::Octree8));
      return 0;
    }
    require(argc == 1, "unexpected test arguments");
    check_radial(0.0, 0.017);
    check_radial(0.071, -0.009);
    check_radial_range();
    const auto path = std::filesystem::path("sparse_surface_test_fixture.svo");
    for (const auto branching : {svo::BranchingMode::Octree8, svo::BranchingMode::Wide4}) {
      svo::save_svo(path.string(), density_fixture(branching));
      const auto scene = svo::load_svo(path.string());
      std::filesystem::remove(path);
      check_density(scene);
    }
    check_padding();
    check_density_grid_precision();
    check_shared_descriptors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
