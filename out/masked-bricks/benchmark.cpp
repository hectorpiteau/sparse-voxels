#include <svo/MaskedBricks.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/ext/vector_double3.hpp>

#include <svo/Camera.hpp>
#include <svo/Query.hpp>
#include <svo/Raycast.hpp>
#include <svo/Serialization.hpp>

#include "PointQueryInternal.hpp"

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kTrials = 9;
constexpr int kPointCount = 131072;
constexpr int kCameraEdge = 48;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Scene {
  std::string name;
  std::shared_ptr<svo::Octree> tree;
  std::vector<svo::Camera> cameras;
};

std::uint32_t mix_bits(std::uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  return value ^ (value >> 16);
}

Scene synthetic(const std::string& name) {
  svo::BuildOptions options;
  options.max_depth = 7;
  options.root_bounds = {glm::vec3{-2.0f, -1.5f, 0.0f}, glm::vec3{2.0f, 1.5f, 2.0f}};
  const int size = 1 << options.max_depth;
  std::vector<glm::ivec3> voxels;
  std::vector<std::uint32_t> remap;
  for (int z = 0; z < size; ++z) {
    for (int y = 0; y < size; ++y) {
      for (int x = 0; x < size; ++x) {
        const glm::vec3 point = glm::vec3{x, y, z} + 0.5f - size * 0.5f;
        const float radius2 = point.x * point.x + point.y * point.y + point.z * point.z;
        const auto hash = mix_bits(static_cast<std::uint32_t>((z * size + y) * size + x));
        const auto coarse = mix_bits(static_cast<std::uint32_t>(((z / 8) * 16 + y / 8) * 16 + x / 8));
        const bool occupied =
            name == "homogeneous" ? std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)}) < 40 :
            name == "shell" ? radius2 >= 46 * 46 && radius2 < 48 * 48 :
            (hash % 2000 < 7) || (coarse % 13 == 0 && hash % 100 < 16);
        if (occupied) {
          voxels.emplace_back(x, y, z);
          if (name == "irregular") {
            remap.push_back(1u + hash % 4093u);
          }
        }
      }
    }
  }
  auto tree = std::make_shared<svo::Octree>(remap.empty()
      ? svo::Octree::from_voxels_cpu(voxels, options)
      : svo::Octree::from_voxels_cpu(voxels, remap, options));
  std::vector<svo::Camera> cameras;
  for (const glm::vec3 origin : std::array<glm::vec3, 3>{{{4.3f, 2.2f, 5.5f}, {-4.8f, 2.1f, 3.7f},
                                                         {2.3f, -4.9f, 3.1f}}}) {
    cameras.push_back(svo::Camera::look_at(
        origin, {0, 0, 1}, {0, 0, 1}, kCameraEdge, kCameraEdge, 43.0f));
  }
  return {name, std::move(tree), std::move(cameras)};
}

Scene lego(const std::string& filename, const std::string& camera_file) {
  auto tree = std::make_shared<svo::Octree>(svo::load_svo(filename).tree);
  std::ifstream poses(camera_file);
  std::vector<svo::Camera> cameras;
  glm::vec3 origin, target, up;
  float fov;
  while (poses >> origin.x >> origin.y >> origin.z >> target.x >> target.y >> target.z >>
         up.x >> up.y >> up.z >> fov) {
    cameras.push_back(svo::Camera::look_at(origin, target, up, kCameraEdge, kCameraEdge, fov));
  }
  if (cameras.size() != 3 || tree->leaf_specs().size() != static_cast<std::size_t>(tree->num_leaves())) {
    throw std::runtime_error("Lego benchmark requires three poses and a saved scene with leaf specs");
  }
  return {"lego", std::move(tree), std::move(cameras)};
}

std::vector<glm::vec3> input_points(const svo::Octree& tree) {
  std::mt19937 rng(1275);
  const float size = static_cast<float>(1 << tree.max_depth());
  const auto& bounds = tree.root_bounds();
  const auto extent = bounds[1] - bounds[0];
  const auto& specs = tree.leaf_specs();
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::uniform_int_distribution<std::size_t> sample_leaf(0, specs.size() - 1);
  std::vector<glm::vec3> points;
  points.reserve(kPointCount);
  for (int i = 0; i < kPointCount; ++i) {
    if (i % 2 == 0) {
      const auto& leaf = specs[sample_leaf(rng)];
      const auto half = 0.5f * (1 << (tree.max_depth() - leaf.depth));
      points.push_back(bounds[0] + extent * ((glm::vec3(leaf.coord_min) + half) / size));
    } else {
      points.push_back(bounds[0] + extent * glm::vec3{unit(rng), unit(rng), unit(rng)});
    }
  }
  return points;
}

svo::RayBatch input_rays(const Scene& scene) {
  svo::RayBatch batch;
  batch.width = kCameraEdge;
  batch.height = kCameraEdge * static_cast<int>(scene.cameras.size());
  for (const auto& camera : scene.cameras) {
    const auto rays = svo::generate_rays_cpu(camera);
    batch.origins.insert(batch.origins.end(), rays.origins.begin(), rays.origins.end());
    batch.directions.insert(batch.directions.end(), rays.directions.begin(), rays.directions.end());
  }
  return batch;
}

// The exact common fine-grid DDA times leaf discovery from ray inputs to first hit.
// The hierarchical library raycast is also timed as a separate native reference.
struct Hit {
  std::int32_t leaf_id = -1;
  double t = std::numeric_limits<double>::infinity();
  bool operator==(const Hit&) const = default;
};

template <typename Query>
std::vector<Hit> march(
    const svo::Octree& tree, const svo::RayBatch& rays, const Query& query, std::size_t* visited = nullptr) {
  const auto& bounds = tree.root_bounds();
  const int size = 1 << tree.max_depth();
  const glm::dvec3 cell_extent = (glm::dvec3(bounds[1]) - glm::dvec3(bounds[0])) / static_cast<double>(size);
  std::vector<Hit> hits(rays.origins.size());
  for (std::size_t i = 0; i < rays.origins.size(); ++i) {
    const glm::dvec3 origin = (glm::dvec3(rays.origins[i]) - glm::dvec3(bounds[0])) / cell_extent;
    const glm::dvec3 direction = glm::dvec3(rays.directions[i]) / cell_extent;
    double entry = 0;
    double exit = std::numeric_limits<double>::infinity();
    for (int axis = 0; axis < 3; ++axis) {
      if (direction[axis] == 0.0) {
        if (origin[axis] < 0 || origin[axis] >= size) {
          exit = -1;
        }
        continue;
      }
      const double a = -origin[axis] / direction[axis];
      const double b = (size - origin[axis]) / direction[axis];
      entry = std::max(entry, std::min(a, b));
      exit = std::min(exit, std::max(a, b));
    }
    if (entry >= exit) {
      continue;
    }

    glm::ivec3 voxel, step;
    glm::dvec3 next, delta;
    for (int axis = 0; axis < 3; ++axis) {
      const double point = origin[axis] + entry * direction[axis];
      const double lower = std::floor(point);
      step[axis] = direction[axis] < 0 ? -1 : (direction[axis] > 0 ? 1 : 0);
      voxel[axis] = std::clamp(static_cast<int>(lower) - (point == lower && step[axis] < 0), 0, size - 1);
      const int boundary = voxel[axis] + (step[axis] > 0);
      next[axis] = step[axis] == 0 ? std::numeric_limits<double>::infinity()
                                  : (boundary - origin[axis]) / direction[axis];
      delta[axis] = step[axis] == 0 ? std::numeric_limits<double>::infinity()
                                   : std::abs(1 / direction[axis]);
    }
    double t = entry;
    while (t < exit) {
      if (visited) {
        ++*visited;
      }
      const auto leaf_id = query(voxel);
      if (leaf_id >= 0) {
        hits[i] = {leaf_id, t};
        break;
      }
      t = std::min({next.x, next.y, next.z});
      bool inside = true;
      for (int axis = 0; axis < 3; ++axis) {
        if (next[axis] == t) {
          voxel[axis] += step[axis];
          next[axis] += delta[axis];
          inside &= voxel[axis] >= 0 && voxel[axis] < size;
        }
      }
      if (!inside) {
        break;
      }
    }
  }
  return hits;
}

struct Workload {
  const svo::Octree& tree;
  std::vector<glm::vec3> points;
  svo::RayBatch rays;
  std::vector<std::int32_t> ids;
  std::vector<std::int32_t> payloads;
  std::size_t ray_voxels = 0;
  std::vector<Hit> ray_hits;
  svo::RaycastBatch native;

  explicit Workload(const Scene& scene)
      : tree(*scene.tree), points(input_points(tree)), rays(input_rays(scene)),
        ids(svo::query_points(tree, points)), payloads(svo::query_payload_indices(tree, points)),
        ray_hits(march(tree, rays, [&](glm::ivec3 voxel) {
          return svo::detail::query_voxel_in_tree(tree, voxel, {});
        }, &ray_voxels)), native(svo::raycast_cpu(tree, rays)) {}
};

void benchmark_trial(
    const Scene& scene, const Workload& input, int trial, int edge, std::ofstream& samples,
    std::ofstream& storage) {
  auto start = Clock::now();
  std::unique_ptr<svo::MaskedBrickIndex> index;
  if (edge != 0) {
    index = std::make_unique<svo::MaskedBrickIndex>(scene.tree, edge);
  }
  const double convert_ms = index ? elapsed_ms(start) : 0.0;

  start = Clock::now();
  const auto ids = index ? index->query_points(input.points) : svo::query_points(input.tree, input.points);
  const double leaf_ms = elapsed_ms(start);
  start = Clock::now();
  const auto payloads = index ? index->query_points(input.points, true)
                              : svo::query_payload_indices(input.tree, input.points);
  const double payload_ms = elapsed_ms(start);
  if (ids != input.ids || payloads != input.payloads) {
    throw std::runtime_error("point mismatch in " + scene.name);
  }

  start = Clock::now();
  const auto hits = index
      ? march(input.tree, input.rays, [&](glm::ivec3 voxel) { return index->query_voxel(voxel); })
      : march(input.tree, input.rays, [&](glm::ivec3 voxel) {
          return svo::detail::query_voxel_in_tree(input.tree, voxel, {});
        });
  const double dda_ms = elapsed_ms(start);
  if (hits != input.ray_hits) {
    throw std::runtime_error("DDA mismatch in " + scene.name);
  }

  if (trial < 0) {
    return;
  }
  samples << scene.name << ',' << trial << ',' << edge << ',' << convert_ms << ',' << leaf_ms << ','
          << payload_ms << ',' << dda_ms << ',';
  if (edge == 0) {
    start = Clock::now();
    const auto native = svo::raycast_cpu(input.tree, input.rays);
    const double native_ms = elapsed_ms(start);
    if (native.leaf_ids != input.native.leaf_ids || native.t != input.native.t) {
      throw std::runtime_error("native raycast changed across paired trials in " + scene.name);
    }
    samples << native_ms;
  }
  samples << '\n';
  if (trial != 0 || !index) {
    return;
  }
  const auto stats = index->stats();
  storage << scene.name << ',' << edge << ',' << stats.indexed_leaves << ',' << stats.fallback_leaves << ','
          << stats.fallback_voxels << ',' << stats.dense_directory << ',' << stats.directory_empty_slots << ','
          << stats.full_bricks << ','
          << stats.masked_bricks << ',' << stats.sparse_bricks << ',' << stats.object_bytes << ','
          << stats.directory_bytes << ',' << stats.header_bytes << ',' << stats.mask_bytes << ','
          << stats.sparse_slot_bytes << ',' << stats.leaf_id_bytes << ',' << stats.payload_bytes << ','
          << stats.index_bytes() << ',' << stats.retained_tree_bytes << '\n';
}

void run_scene(const Scene& scene, std::ofstream& samples, std::ofstream& storage, std::ofstream& scenes) {
  const Workload input(scene);
  const auto& tree = input.tree;
  std::size_t point_hits = 0;
  std::size_t coarse_points = 0;
  for (const auto id : input.ids) {
    if (id >= 0) {
      ++point_hits;
      coarse_points += tree.leaf_specs()[id].depth < tree.max_depth();
    }
  }
  std::size_t dda_hits = 0;
  std::size_t exact_disagreements = 0;
  for (std::size_t i = 0; i < input.ray_hits.size(); ++i) {
    const auto& dda = input.ray_hits[i];
    dda_hits += dda.leaf_id >= 0;
    if (dda.leaf_id != input.native.leaf_ids[i] ||
        (dda.leaf_id >= 0 && std::abs(dda.t - input.native.t[i]) > 2e-5)) {
      ++exact_disagreements;
    }
  }
  const auto node_bytes = tree.nodes().capacity() * sizeof(svo::NodeDescriptor) +
      tree.wide_nodes().capacity() * sizeof(svo::WideNodeDescriptor);
  const auto payload_bytes = tree.leaf_payload_indices().capacity() * sizeof(std::uint32_t);
  const auto spec_bytes = tree.leaf_specs().capacity() * sizeof(svo::LeafSpec);
  scenes << scene.name << ',' << svo::branching_mode_name(tree.branching()) << ',' << tree.max_depth() << ','
         << tree.num_nodes() << ',' << tree.num_leaves() << ',' << node_bytes << ',' << payload_bytes << ','
         << spec_bytes << ',' << sizeof(svo::Octree) << ',' << input.points.size() << ',' << point_hits << ','
         << coarse_points << ',' << input.rays.origins.size() << ',' << input.ray_voxels << ',' << dda_hits << ','
         << exact_disagreements << ','
         << tree.nodes().size() * sizeof(svo::NodeDescriptor) + tree.wide_nodes().size() * sizeof(svo::WideNodeDescriptor)
         << ',' << tree.leaf_payload_indices().size() * sizeof(std::uint32_t) << '\n';

  constexpr std::array edges{0, 4, 8};
  for (int trial = -1; trial < kTrials; ++trial) {
    for (int ordinal = 0; ordinal < static_cast<int>(edges.size()); ++ordinal) {
      const int variant = (ordinal + std::max(trial, 0)) % static_cast<int>(edges.size());
      benchmark_trial(scene, input, trial, edges[variant], samples, storage);
    }
  }
  std::cerr << "Finished " << scene.name << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: svo_masked_bricks_benchmark lego.svo cameras.txt output_dir\n";
    return 2;
  }
  const std::filesystem::path output = argv[3];
  std::ofstream samples(output / "samples.csv");
  std::ofstream storage(output / "storage.csv");
  std::ofstream scenes(output / "scenes.csv");
  if (!samples || !storage || !scenes) {
    throw std::runtime_error("could not open benchmark outputs");
  }
  samples << "scene,trial,edge,convert_ms,leaf_lookup_ms,payload_lookup_ms,dda_ms,native_raycast_ms\n";
  samples << std::fixed << std::setprecision(6);
  storage << "scene,edge,indexed_leaves,fallback_leaves,fallback_voxels,dense_directory,directory_empty_slots,full_bricks,masked_bricks,"
             "sparse_bricks,object_bytes,directory_bytes,header_bytes,mask_bytes,sparse_slot_bytes,"
             "leaf_id_bytes,payload_bytes,index_bytes,retained_tree_bytes\n";
  scenes << "scene,branching,depth,nodes,leaves,node_bytes,payload_bytes,spec_bytes,tree_object_bytes,"
            "points,point_hits,coarse_point_hits,rays,dda_voxels,dda_hits,dda_vs_native_disagreements,logical_node_bytes,logical_payload_bytes\n";

  for (const auto* name : {"homogeneous", "shell", "irregular"}) {
    run_scene(synthetic(name), samples, storage, scenes);
  }
  run_scene(lego(argv[1], argv[2]), samples, storage, scenes);
}
