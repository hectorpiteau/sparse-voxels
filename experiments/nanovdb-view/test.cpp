#include "NanoVdbView.hpp"

#include <svo/DeviceBuffer.hpp>
#include <svo/Query.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check(const svo::Octree& tree, const std::vector<glm::vec3>& points,
           std::size_t expected_levels, bool cuda) {
  const svo::experimental::NanoVdbView view(tree);
  const auto storage = view.storage();
  expect(storage.active_voxels == static_cast<std::size_t>(tree.num_leaves()), "one entry per leaf");
  expect(storage.grids == expected_levels, "one grid per occupied depth");
#if SVO_ENABLE_CUDA
  svo::experimental::NanoVdbCudaView device;
  svo::DeviceBuffer<glm::vec3> device_points;
  svo::DeviceBuffer<std::int32_t> device_results;
  if (cuda) {
    device = view.upload_cuda();
    device_points = svo::DeviceBuffer<glm::vec3>::from_host(points, svo::Device::CUDA);
    device_results.allocate(points.size(), svo::Device::CUDA);
  }
#else
  expect(!cuda, "CUDA build required");
#endif

  for (const bool rows : {false, true}) {
    svo::QueryOptions options;
    options.return_payload_indices = rows;
    const auto expected = svo::query_points(tree, points, options);
    expect(view.query(points, rows) == expected, "host query differs from Octree");
    expect(view.query({}, rows).empty(), "empty host batch");
#if SVO_ENABLE_CUDA
    if (cuda) {
      device.query(nullptr, nullptr, 0, rows);
      device.query(device_points.data(), device_results.data(), points.size(), rows);
      expect(device_results.to_host() == expected, "CUDA query differs from Octree");
    }
#endif
  }
}

void run(bool cuda) {
  svo::BuildOptions options;
  options.max_depth = 5;
  options.root_bounds = {glm::vec3{-13.0f, 2.0f, -4.0f}, glm::vec3{3.0f, 10.0f, 28.0f}};
  const auto tree = svo::Octree::from_voxels_cpu(
      {{31, 31, 31}, {8, 1, 2}, {0, 0, 0}, {7, 1, 2}, {1, 0, 0}},
      {17, 7, 99, 15, 7}, options);
  const auto minimum = options.root_bounds[0];
  const auto maximum = options.root_bounds[1];
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<glm::vec3> points{
      minimum, maximum, {nan, 2.0f, -4.0f}, {inf, 2.0f, -4.0f},
      {std::nextafter(minimum.x, -inf), minimum.y, minimum.z},
      {std::nextafter(maximum.x, -inf), minimum.y, minimum.z},
      {minimum.x, maximum.y, minimum.z}, {minimum.x, minimum.y, maximum.z}};
  const glm::vec3 step = (maximum - minimum) / 32.0f;
  for (int x = 0; x < 32; ++x) {
    for (int y = 0; y < 32; ++y) {
      for (int z = 0; z < 32; ++z) {
        const glm::vec3 corner = minimum + step * glm::vec3{x, y, z};
        points.push_back(corner);
        points.push_back(corner + 0.5f * step);
        points.push_back({std::nextafter(corner.x, -inf), corner.y, corner.z});
      }
    }
  }
  const auto rows = svo::query_payload_indices(tree, points);
  expect(rows[0] == 99 && rows[1] == -1, "baseline root boundary and remapped row");
  check(tree, points, 1, cuda);

  // Old files and ordinary Wide4 builds can lack leaf specs.
  const svo::Octree without_specs(
      tree.max_depth(), tree.device(), tree.root_bounds(), tree.nodes(), tree.leaf_payload_indices());
  check(without_specs, points, 1, cuda);
  options.max_depth = 4;
  options.branching = svo::BranchingMode::Wide4;
  check(svo::Octree::from_voxels_cpu({{0, 0, 0}, {15, 15, 15}}, {2, 4}, options), points, 1, cuda);

  options.branching = svo::BranchingMode::Octree8;
  options.max_depth = 5;
  const auto mixed = svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 1, 20}, {{16, 0, 0}, 3, 11}, {{31, 31, 31}, 5, 20}}, options);
  check(mixed, points, 3, cuda);

  // The coarse leaf alone would fill 2^60 finest cells.
  options.max_depth = 21;
  options.root_bounds = svo::default_root_bounds();
  check(svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 1, 41}, {{1 << 20, 0, 0}, 21, 40}}, options),
      {{0.49f, 0.49f, 0.49f}, {0.5f, 0, 0}, {0.6f, 0, 0}, {1, 0, 0}}, 2, cuda);

  options.max_depth = 0;
  check(svo::Octree::from_voxels_cpu({}, options), {{0, 0, 0}, {0.5f, 0, 0}}, 0, cuda);
  check(svo::Octree::from_voxels_cpu({{0, 0, 0}}, {61}, options),
        {{0, 0, 0}, {0.5f, 0.5f, 0.5f}, {1, 0, 0}}, 1, cuda);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc == 2 && std::string_view(argv[1]) == "--cuda");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
