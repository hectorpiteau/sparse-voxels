#include <svo/Builder.hpp>
#include <svo/Error.hpp>
#include <svo/Octree.hpp>
#include <svo/VoxelRegularization.hpp>

#include <glm/ext/vector_int3.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void require_close(double actual, double expected, double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << message << ": actual=" << actual << " expected=" << expected << '\n';
    std::exit(1);
  }
}

template <typename Function>
void require_validation_error(Function&& function, const std::string& message) {
  bool threw = false;
  try {
    function();
  } catch (const svo::ValidationError&) {
    threw = true;
  }
  require(threw, message);
}

svo::Octree dense_depth_one_tree() {
  svo::BuildOptions options;
  options.max_depth = 1;
  return svo::Octree::from_voxels_cpu(
      {
          {0, 0, 0},
          {1, 0, 0},
          {0, 1, 0},
          {1, 1, 0},
          {0, 0, 1},
          {1, 0, 1},
          {0, 1, 1},
          {1, 1, 1},
      },
      options);
}

void test_empty_single_and_sparse_trees() {
  svo::BuildOptions options;
  options.max_depth = 2;
  const svo::VoxelAdjacency empty =
      svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({}, options));
  require(empty.num_edges() == 0, "empty tree adjacency should have no edges");

  const svo::VoxelAdjacency single =
      svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({{0, 0, 0}}, options));
  require(single.num_edges() == 0, "single leaf adjacency should have no edges");

  const svo::VoxelAdjacency separated =
      svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({{0, 0, 0}, {2, 0, 0}}, options));
  require(separated.num_edges() == 0, "leaves separated by empty space should not be adjacent");
}

void test_dense_depth_one_edges() {
  const svo::VoxelAdjacency adjacency = svo::build_voxel_adjacency(dense_depth_one_tree());
  require(adjacency.num_edges() == 12, "dense 2x2x2 tree should have twelve face edges");
  require(adjacency.memory_bytes() == 12 * 13, "adjacency should use compact SoA storage");

  int axis_counts[3] = {0, 0, 0};
  for (std::size_t index = 0; index < adjacency.num_edges(); ++index) {
    ++axis_counts[adjacency.axes()[index]];
    require_close(adjacency.weights()[index], 0.5, 1e-6, "unit-root dense edge weight");
  }
  for (int count : axis_counts) {
    require(count == 4, "dense tree should have four edges per axis");
  }
}

void test_mixed_depth_interface() {
  svo::BuildOptions options;
  options.max_depth = 2;
  const svo::Octree tree = svo::Octree::from_leaf_specs_cpu(
      {
          {{0, 0, 0}, 1, 0u},
          {{2, 0, 0}, 2, 1u},
          {{2, 1, 0}, 2, 2u},
          {{2, 0, 1}, 2, 3u},
          {{2, 1, 1}, 2, 4u},
      },
      options);
  const svo::VoxelAdjacency adjacency = svo::build_voxel_adjacency(tree);
  require(adjacency.num_edges() == 8, "mixed-depth scene should include four cross-face and four fine edges");

  int cross_face_edges = 0;
  for (std::size_t index = 0; index < adjacency.num_edges(); ++index) {
    if (adjacency.sources()[index] == 0u || adjacency.destinations()[index] == 0u) {
      ++cross_face_edges;
      require(adjacency.axes()[index] == 0u, "coarse/fine interface should be X-aligned");
      require_close(adjacency.weights()[index], 1.0 / 6.0, 1e-6, "coarse/fine physical weight");
    }
  }
  require(cross_face_edges == 4, "coarse face should pair with all four touching fine leaves");
}

void test_anisotropic_root_weight() {
  svo::BuildOptions options;
  options.max_depth = 1;
  options.root_bounds = {
      glm::vec3{0.0f, 0.0f, 0.0f},
      glm::vec3{2.0f, 4.0f, 8.0f}};
  const svo::VoxelAdjacency adjacency = svo::build_voxel_adjacency(
      svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 0, 0}}, options));
  require(adjacency.num_edges() == 1, "two touching leaves should emit one edge");
  require_close(adjacency.weights()[0], 8.0, 1e-6, "anisotropic face area over center distance");
}

void test_loss_penalties_reductions_and_importance() {
  svo::BuildOptions options;
  options.max_depth = 1;
  const svo::VoxelAdjacency adjacency = svo::build_voxel_adjacency(
      svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 0, 0}}, options));
  const std::vector<float> scalar_values{1.0f, 3.0f};

  svo::VoxelLossOptions loss_options;
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          scalar_values.data(),
          scalar_values.size(),
          1,
          nullptr,
          loss_options),
      4.0,
      1e-6,
      "L2 mean should normalize geometric weight");

  loss_options.penalty = svo::VoxelPenalty::L1;
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          scalar_values.data(),
          scalar_values.size(),
          1,
          nullptr,
          loss_options),
      2.0,
      1e-6,
      "L1 loss");

  loss_options.penalty = svo::VoxelPenalty::Huber;
  loss_options.huber_delta = 0.5f;
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          scalar_values.data(),
          scalar_values.size(),
          1,
          nullptr,
          loss_options),
      0.875,
      1e-6,
      "Huber loss");

  const std::vector<float> importance{0.0f, 0.5f};
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          scalar_values.data(),
          scalar_values.size(),
          1,
          importance.data(),
          loss_options),
      0.21875,
      1e-6,
      "importance should scale numerator but not geometric normalizer");

  loss_options.penalty = svo::VoxelPenalty::L2;
  loss_options.reduction = svo::VoxelReduction::Sum;
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          scalar_values.data(),
          scalar_values.size(),
          1,
          nullptr,
          loss_options),
      2.0,
      1e-6,
      "sum reduction should retain the geometric weight");

  const std::vector<double> vector_values{1.0, 2.0, 3.0, 6.0};
  loss_options.reduction = svo::VoxelReduction::Mean;
  require_close(
      svo::voxel_neighbor_loss_double(
          adjacency,
          vector_values.data(),
          2,
          2,
          nullptr,
          loss_options),
      10.0,
      1e-12,
      "multichannel loss should average channels");
}

void test_axis_weights_and_validation() {
  const svo::VoxelAdjacency adjacency = svo::build_voxel_adjacency(dense_depth_one_tree());
  const std::vector<float> values(8, 1.0f);
  svo::VoxelLossOptions options;
  options.axis_weights[0] = 0.0f;
  options.axis_weights[1] = 0.0f;
  options.axis_weights[2] = 0.0f;
  require_close(
      svo::voxel_neighbor_loss_float(
          adjacency,
          values.data(),
          values.size(),
          1,
          nullptr,
          options),
      0.0,
      0.0,
      "zero axis weights should return zero");

  svo::BuildOptions wide_options;
  wide_options.max_depth = 2;
  wide_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree wide =
      svo::Octree::from_voxels_cpu({{0, 0, 0}}, wide_options);
  require_validation_error(
      [&] { (void)svo::build_voxel_adjacency(wide); },
      "wide4 adjacency should fail clearly");
}

}  // namespace

int main() {
  test_empty_single_and_sparse_trees();
  test_dense_depth_one_edges();
  test_mixed_depth_interface();
  test_anisotropic_root_weight();
  test_loss_penalties_reductions_and_importance();
  test_axis_weights_and_validation();
  return 0;
}
