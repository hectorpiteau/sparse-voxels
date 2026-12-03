#include "extract.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <glm/geometric.hpp>
#include <svo/Error.hpp>

namespace sparse_surface {
namespace {

using Coord = glm::ivec3;
using Vec = glm::dvec3;

constexpr std::array<Coord, 8> kCorners{{
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
}};

// Each face has the same diagonal when seen from either incident cube.
constexpr std::array<std::array<int, 4>, 6> kTetrahedra{{
    {0, 1, 3, 7}, {0, 1, 5, 7}, {0, 2, 3, 7},
    {0, 2, 6, 7}, {0, 4, 5, 7}, {0, 4, 6, 7},
}};

bool in_box(Coord p, Coord lo, Coord hi) {
  return p.x >= lo.x && p.y >= lo.y && p.z >= lo.z &&
         p.x < hi.x && p.y < hi.y && p.z < hi.z;
}

template <typename Visit>
void for_box(Coord lo, Coord hi, Visit visit) {
  for (int z = lo.z; z < hi.z; ++z) {
    for (int y = lo.y; y < hi.y; ++y) {
      for (int x = lo.x; x < hi.x; ++x) {
        visit(Coord{x, y, z});
      }
    }
  }
}

struct Grid {
  Vec origin;
  Vec step;

  Vec world(Vec p) const { return origin + step * p; }
};

Grid make_grid(Vec minimum, Vec maximum, int resolution, double sample_offset) {
  if (resolution < 1 || !std::has_single_bit(static_cast<unsigned>(resolution))) {
    throw svo::ValidationError("grid resolution must be a positive power of two");
  }
  const Vec step = (maximum - minimum) / double(resolution);
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(minimum[axis]) || !std::isfinite(step[axis]) || step[axis] <= 0.0) {
      throw svo::ValidationError("grid bounds must be finite and increasing");
    }
    const double limit = std::max(std::abs(minimum[axis]), std::abs(maximum[axis])) +
                         step[axis] * sample_offset;
    if (!std::isfinite(limit) ||
        step[axis] < std::nextafter(limit, std::numeric_limits<double>::infinity()) - limit) {
      throw svo::ValidationError("grid samples exceed world-coordinate precision");
    }
  }
  return {minimum + step * sample_offset, step};
}

struct Edge {
  Coord a;
  Coord b;

  bool operator==(const Edge&) const = default;
};

struct EdgeHash {
  std::size_t operator()(const Edge& edge) const {
    std::uint64_t hash = 14695981039346656037ull;
    for (const Coord& p : {edge.a, edge.b}) {
      for (int axis = 0; axis < 3; ++axis) {
        hash = (hash ^ static_cast<std::uint32_t>(p[axis])) * 1099511628211ull;
      }
    }
    return static_cast<std::size_t>(hash);
  }
};

struct Crossing {
  Edge edge;
  Vec index_position;
};

Crossing crossing(Coord a, Coord b, double va, double vb) {
  // Weld intersections at an exact-isovalue sample regardless of incident edge.
  if (va == 0.0) {
    return {{a, a}, Vec(a)};
  }
  if (vb == 0.0) {
    return {{b, b}, Vec(b)};
  }
  if (std::tie(a.x, a.y, a.z) > std::tie(b.x, b.y, b.z)) {
    std::swap(a, b);
    std::swap(va, vb);
  }
  const double span = va - vb;
  const double fraction = std::isfinite(span) ? va / span : (0.5 * va) / (0.5 * va - 0.5 * vb);
  return {{a, b}, Vec(a) + fraction * Vec(b - a)};
}

class Contour {
 public:
  explicit Contour(Grid grid) : grid_(grid) {}

  Mesh mesh;

  void cube(Coord origin, const std::array<double, 8>& values) {
    const auto inside_count = std::count_if(values.begin(), values.end(), [](double v) { return v < 0.0; });
    if (inside_count == 0 || inside_count == 8) {
      return;
    }
    for (const auto& tetra : kTetrahedra) {
      std::array<int, 4> inside{}, outside{};
      int ni = 0, no = 0;
      for (int corner : tetra) {
        if (values[corner] < 0.0) {
          inside[ni++] = corner;
        } else {
          outside[no++] = corner;
        }
      }
      if (ni == 0 || no == 0) {
        continue;
      }
      const auto intersect = [&](int i, int j) {
        return crossing(origin + kCorners[i], origin + kCorners[j], values[i], values[j]);
      };
      // Any chord from the negative side to the positive side gives the outward sign.
      const Vec outward(kCorners[outside[0]] - kCorners[inside[0]]);
      if (ni == 1) {
        triangle(intersect(inside[0], outside[0]), intersect(inside[0], outside[1]),
                 intersect(inside[0], outside[2]), outward);
      } else if (no == 1) {
        triangle(intersect(inside[0], outside[0]), intersect(inside[1], outside[0]),
                 intersect(inside[2], outside[0]), outward);
      } else {
        const auto a = intersect(inside[0], outside[0]);
        const auto b = intersect(inside[0], outside[1]);
        const auto c = intersect(inside[1], outside[1]);
        const auto d = intersect(inside[1], outside[0]);
        triangle(a, b, c, outward);
        triangle(a, c, d, outward);
      }
    }
  }

 private:
  void triangle(const Crossing& a, const Crossing& b, const Crossing& c, Vec outward) {
    const double orientation = glm::dot(glm::cross(b.index_position - a.index_position,
                                                  c.index_position - a.index_position), outward);
    if (orientation == 0.0) {
      if (a.edge == b.edge || b.edge == c.edge || c.edge == a.edge) {
        return;
      }
      throw svo::ValidationError("surface crossings exceed grid-coordinate precision");
    }
    std::array indices{vertex(a), vertex(b), vertex(c)};
    const auto& points = mesh.vertices;
    const Vec ab = (points[indices[1]] - points[indices[0]]) / grid_.step;
    const Vec ac = (points[indices[2]] - points[indices[0]]) / grid_.step;
    if (glm::cross(ab, ac) == Vec(0)) {
      throw svo::ValidationError("surface crossings exceed world-coordinate precision");
    }
    if (orientation < 0.0) {
      std::swap(indices[1], indices[2]);
    }
    mesh.triangles.push_back(indices);
  }

  std::uint32_t vertex(const Crossing& p) {
    if (mesh.vertices.size() >= std::numeric_limits<std::uint32_t>::max()) {
      throw svo::ValidationError("mesh exceeds the 32-bit vertex index range");
    }
    const auto [it, inserted] = vertex_ids_.try_emplace(
        p.edge, static_cast<std::uint32_t>(mesh.vertices.size()));
    if (inserted) {
      mesh.vertices.push_back(grid_.world(p.index_position));
    }
    return it->second;
  }

  Grid grid_;
  std::unordered_map<Edge, std::uint32_t, EdgeHash> vertex_ids_;
};

class DenseSamples {
 public:
  DenseSamples(int resolution, int padding, double fill)
      : padding_(padding), stride_(checked_stride(resolution, padding)),
        values_(stride_ * stride_ * stride_, fill) {}

  double& operator[](Coord p) {
    p += Coord(padding_);
    return values_[p.x + stride_ * (p.y + stride_ * p.z)];
  }

  std::size_t size() const { return values_.size(); }

 private:
  static std::size_t checked_stride(int resolution, int padding) {
    if (resolution > 256) {
      throw svo::ValidationError("the dense reference is limited to a resolution of 256");
    }
    return static_cast<std::size_t>(resolution + 1 + padding);
  }

  int padding_;
  std::size_t stride_;
  std::vector<double> values_;
};

template <typename Sample>
void contour_cube(Contour& contour, Coord p, Sample sample) {
  ++contour.mesh.cells;
  std::array<double, 8> values;
  for (std::size_t i = 0; i < kCorners.size(); ++i) {
    values[i] = sample(p + kCorners[i]);
  }
  contour.cube(p, values);
}

double radial_length(Vec v) {
  const double squared = glm::dot(v, v);
  if (squared >= std::numeric_limits<double>::min() && std::isfinite(squared)) {
    return std::sqrt(squared);
  }
  return std::hypot(v.x, v.y, v.z);
}

class RadialSearch {
 public:
  RadialSearch(const RadialField& field, Grid grid, Contour& contour)
      : field_(field), grid_(grid), contour_(contour),
        field_scale_(std::max({field.radius, field.half_thickness, std::abs(field.isovalue),
                               std::abs(grid.origin.x), std::abs(grid.origin.y), std::abs(grid.origin.z),
                               std::abs(field.center.x), std::abs(field.center.y), std::abs(field.center.z)})) {}

  double sample(Vec index) {
    ++contour_.mesh.samples;
    const double delta = radial_length(grid_.world(index) - field_.center) - field_.radius;
    const double value = (field_.half_thickness > 0.0 ? std::abs(delta) - field_.half_thickness : delta) -
                         field_.isovalue;
    if (!std::isfinite(value)) {
      throw svo::ValidationError("analytic radial field value exceeds floating-point range");
    }
    return value;
  }

  void visit(Coord p, int size) {
    if (size == 1) {
      contour_cube(contour_, p, [&](Coord q) { return sample(Vec(q)); });
      return;
    }
    const double bound = radial_length(grid_.step * (0.5 * size));
    const double value = sample(Vec(p) + Vec(0.5 * size));
    const double slack = 32.0 * std::numeric_limits<double>::epsilon() *
                         std::max({field_scale_, std::abs(value), bound});
    if (std::abs(value) > bound + slack) {
      ++contour_.mesh.pruned_blocks;
      return;
    }
    for (const Coord& corner : kCorners) {
      visit(p + corner * (size / 2), size / 2);
    }
  }

 private:
  const RadialField& field_;
  Grid grid_;
  Contour& contour_;
  double field_scale_;
};

int resolution_of(const svo::Octree& tree) {
  if (tree.max_depth() < 0 || tree.max_depth() > 30) {
    throw svo::ValidationError("density extraction supports octree depths from 0 to 30");
  }
  return 1 << tree.max_depth();
}

const svo::SerializedArray& find_density(const svo::SerializedScene& scene, std::string_view name) {
  const svo::SerializedArray* found = nullptr;
  for (const auto& array : scene.arrays) {
    if (array.name == name) {
      if (found != nullptr) {
        throw svo::ValidationError("density array name is ambiguous");
      }
      found = &array;
    }
  }
  if (found == nullptr) {
    throw svo::ValidationError("density array is missing");
  }
  const auto& shape = found->shape;
  if (found->dtype != svo::SerializedArrayDType::Float32 ||
      !(shape.size() == 1 || (shape.size() == 2 && shape[1] == 1)) ||
      found->data.size() % sizeof(float) != 0 ||
      shape[0] != found->data.size() / sizeof(float)) {
    throw svo::ValidationError("density array must have float32 shape (N,) or (N,1)");
  }
  return *found;
}

struct TileSample {
  double value;
  int size;
};

class DensitySearch {
 public:
  DensitySearch(const svo::Octree& tree, const svo::SerializedArray& array,
                double iso, double background, int resolution, Contour& contour)
      : tree_(tree), array_(array), iso_(iso), background_(iso - background),
        resolution_(resolution), contour_(contour) {
    tree_.validate();
    for (auto row : tree_.leaf_payload_indices()) {
      if (row >= array_.shape[0] || !std::isfinite(value(row))) {
        throw svo::ValidationError("invalid or nonfinite density row");
      }
    }
  }

  template <int Bits, typename Node>
  void run(const std::vector<Node>& nodes, Search search) {
    if (search == Search::Dense) {
      DenseSamples samples(resolution_, 1, background_);
      for_leaves<Bits>(nodes, [&](Coord lo, int size, double v) {
        for_box(lo, lo + Coord(size), [&](Coord p) { samples[p] = v; });
      });
      contour_.mesh.samples = samples.size();
      for_box(Coord(-1), Coord(resolution_), [&](Coord p) {
        contour_cube(contour_, p, [&](Coord q) { return samples[q]; });
      });
      return;
    }

    for_leaves<Bits>(nodes, [&](Coord lo, int size, double v) {
      if (v >= 0.0) {
        return;
      }
      const Coord hi = lo + Coord(size);
      // Partition the one-cell border by the first axis on which it touches the leaf boundary.
      Coord border_lo = lo - Coord(1);
      Coord border_hi = hi;
      for (int axis = 0; axis < 3; ++axis) {
        for (int plane : {lo[axis] - 1, hi[axis] - 1}) {
          Coord slab_lo = border_lo;
          Coord slab_hi = border_hi;
          slab_lo[axis] = plane;
          slab_hi[axis] = plane + 1;
          for_box(slab_lo, slab_hi, [&](Coord p) {
            visit_density_cube<Bits>(p, lo, hi, {v, size}, nodes);
          });
        }
        ++border_lo[axis];
        --border_hi[axis];
      }
    });
  }

 private:
  template <int Bits, typename Node, typename Visit>
  void for_leaves(const std::vector<Node>& nodes, const Visit& visit) const {
    if (tree_.leaf_payload_indices().empty()) {
      return;
    }
    if (tree_.max_depth() == 0) {
      visit(Coord(0), 1, value(tree_.leaf_payload_indices().front()));
    } else {
      std::vector<bool> visited(nodes.size());
      walk_node<Bits>(nodes, 0, Coord(0), tree_.max_depth() - Bits, visited, visit);
    }
  }

  template <int Bits, typename Node, typename Visit>
  void walk_node(const std::vector<Node>& nodes, std::size_t index, Coord origin, int shift,
                 std::vector<bool>& visited, const Visit& visit) const {
    if (shift < 0) {
      throw svo::ValidationError("octree has an internal node at finest depth");
    }
    if (visited[index]) {
      throw svo::ValidationError("octree has an internal node with multiple references");
    }
    visited[index] = true;
    const auto& node = nodes[index];
    std::size_t leaf = node.payload_base();
    std::size_t internal = node.child_base();
    constexpr int mask = (1 << Bits) - 1;
    const int size = 1 << shift;
    for (std::uint64_t children = node.child_mask(); children != 0; children &= children - 1) {
      const int child = std::countr_zero(children);
      const Coord offset{child & mask, (child >> Bits) & mask, (child >> (2 * Bits)) & mask};
      const Coord lo = origin + offset * size;
      if ((node.leaf_mask() & (std::uint64_t{1} << child)) != 0) {
        visit(lo, size, value(tree_.leaf_payload_indices()[leaf++]));
      } else {
        walk_node<Bits>(nodes, internal++, lo, shift - Bits, visited, visit);
      }
    }
  }

  double value(std::uint32_t row) const {
    float result;
    std::memcpy(&result, array_.data.data() + std::size_t(row) * sizeof(float), sizeof(float));
    return iso_ - result;
  }

  template <int Bits, typename Node>
  TileSample sample(Coord p, const std::vector<Node>& nodes) const {
    if (!in_box(p, Coord(0), Coord(resolution_)) || nodes.empty()) {
      return {background_, 0};
    }
    if (tree_.max_depth() == 0) {
      return {value(tree_.leaf_payload_indices().front()), 1};
    }

    // Integer lookup gives every cell the same tile value at a given center.
    constexpr int mask = (1 << Bits) - 1;
    std::size_t node_index = 0;
    for (int shift = tree_.max_depth() - Bits; shift >= 0; shift -= Bits) {
      const auto& node = nodes[node_index];
      const int child = ((p.x >> shift) & mask) |
                        (((p.y >> shift) & mask) << Bits) |
                        (((p.z >> shift) & mask) << (2 * Bits));
      const std::uint64_t bit = std::uint64_t{1} << child;
      if ((node.child_mask() & bit) == 0) {
        return {background_, 0};
      }
      if ((node.leaf_mask() & bit) != 0) {
        const auto leaf = std::size_t(node.payload_base()) + std::popcount(node.leaf_mask() & (bit - 1));
        return {value(tree_.leaf_payload_indices()[leaf]), 1 << shift};
      }
      node_index = std::size_t(node.child_base()) + std::popcount(node.internal_child_mask() & (bit - 1));
    }
    throw svo::ValidationError("octree has an internal node at finest depth");
  }

  template <int Bits, typename Node>
  void visit_density_cube(Coord origin, Coord lo, Coord hi, TileSample own,
                          const std::vector<Node>& nodes) {
    ++contour_.mesh.cells;
    std::array<double, 8> values;
    bool owns = false;
    bool outside = false;
    bool mixed_depth = false;
    for (std::size_t i = 0; i < kCorners.size(); ++i) {
      const Coord p = origin + kCorners[i];
      const bool own_tile = in_box(p, lo, hi);
      const auto q = own_tile ? own : sample<Bits>(p, nodes);
      ++contour_.mesh.samples;
      if (!owns && q.value < 0.0) {
        // Emit a cube only from the leaf holding its first inside corner.
        if (!own_tile) {
          return;
        }
        owns = true;
      }
      values[i] = q.value;
      outside = outside || q.value >= 0.0;
      mixed_depth = mixed_depth || (q.size != 0 && q.size != own.size);
    }
    if (outside) {
      contour_.mesh.mixed_depth_cells += mixed_depth;
      contour_.cube(origin, values);
    }
  }

  const svo::Octree& tree_;
  const svo::SerializedArray& array_;
  double iso_;
  double background_;
  int resolution_;
  Contour& contour_;
};

}  // namespace

Mesh extract_radial(const RadialField& field, Search search) {
  if (!std::isfinite(field.center.x) || !std::isfinite(field.center.y) || !std::isfinite(field.center.z) ||
      !std::isfinite(field.radius) ||
      field.radius <= 0.0 || !std::isfinite(field.half_thickness) || field.half_thickness < 0.0 ||
      !std::isfinite(field.isovalue)) {
    throw svo::ValidationError("invalid analytic radial field parameters");
  }
  const Grid grid = make_grid(field.min_bound, field.max_bound, field.resolution, 0.0);
  Contour contour(grid);
  RadialSearch radial(field, grid, contour);
  if (search == Search::Sparse) {
    radial.visit(Coord(0), field.resolution);
  } else {
    DenseSamples samples(field.resolution, 0, 0.0);
    for_box(Coord(0), Coord(field.resolution + 1), [&](Coord p) { samples[p] = radial.sample(Vec(p)); });
    for_box(Coord(0), Coord(field.resolution), [&](Coord p) {
      contour_cube(contour, p, [&](Coord q) { return samples[q]; });
    });
  }
  return std::move(contour.mesh);
}

Mesh extract_density(const svo::SerializedScene& scene, std::string_view array_name,
                     double isovalue, double background, Search search) {
  const double max_payload = std::numeric_limits<float>::max();
  if (std::abs(isovalue) > max_payload || std::abs(background) > max_payload || !(background < isovalue)) {
    throw svo::ValidationError("density requires finite float32-range parameters with background below isovalue");
  }
  const auto& tree = scene.tree;
  const int resolution = resolution_of(tree);
  Contour contour(make_grid(Vec(tree.root_bounds()[0]), Vec(tree.root_bounds()[1]), resolution, 0.5));
  DensitySearch density(tree, find_density(scene, array_name), isovalue, background, resolution, contour);
  if (tree.branching() == svo::BranchingMode::Wide4) {
    density.run<2>(tree.wide_nodes(), search);
  } else {
    density.run<1>(tree.nodes(), search);
  }
  return std::move(contour.mesh);
}

}  // namespace sparse_surface
