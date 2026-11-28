#include <svo/Builder.hpp>
#include <svo/Octree.hpp>
#include <svo/VoxelRegularization.hpp>

#include <glm/ext/vector_int3.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void require_close(double actual, double expected, double tolerance, const std::string& message) {
  if (!(std::abs(actual - expected) <= tolerance)) {
    std::cerr << message << ": actual=" << actual << " expected=" << expected << '\n';
    std::exit(1);
  }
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
  for (auto branching : {svo::BranchingMode::Octree8, svo::BranchingMode::Wide4}) {
    options.branching = branching;
    options.max_depth = 2;
    const svo::VoxelAdjacency empty =
        svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({}, options));
    require(empty.num_edges() == 0, "empty tree adjacency should have no edges");

    const svo::VoxelAdjacency separated =
        svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({{0, 0, 0}, {2, 0, 0}}, options));
    require(separated.num_edges() == 0, "leaves separated by empty space should not be adjacent");

    for (int depth : {0, 2}) {
      options.max_depth = depth;
      const svo::VoxelAdjacency single =
          svo::build_voxel_adjacency(svo::Octree::from_voxels_cpu({{0, 0, 0}}, options));
      require(single.num_edges() == 0, "single leaf adjacency should have no edges");
    }
  }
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

void test_octree8_leaf_spec_compatibility() {
  svo::BuildOptions options;
  options.max_depth = 2;
  const svo::Octree original = svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 0, 0}}, options);
  const svo::Octree remapped{
      options.max_depth, svo::Device::CPU, options.root_bounds, original.nodes(),
      {0u, 2u}, original.leaf_specs()};
  remapped.validate();

  const auto original_adjacency = svo::build_voxel_adjacency(original);
  const auto remapped_adjacency = svo::build_voxel_adjacency(remapped);
  require(
      remapped_adjacency.topology_signature() == original_adjacency.topology_signature(),
      "Octree8 signature should follow leaf specs across packed payload remaps");
  require(
      remapped_adjacency.sources() == std::vector<std::uint32_t>{0u} &&
          remapped_adjacency.destinations() == std::vector<std::uint32_t>{1u},
      "Octree8 adjacency should take edge endpoints from leaf specs");
  require(remapped_adjacency.minimum_payload_rows() == 2, "Octree8 loss should require two rows");
  const float values[] = {1.0f, 3.0f};
  require_close(
      svo::voxel_neighbor_loss_float(remapped_adjacency, values, 2, 1, nullptr),
      4.0, 0.0, "Octree8 loss should use the leaf spec rows");

  auto shifted_specs = original.leaf_specs();
  shifted_specs[1].coord_min.x = 2;
  const svo::Octree shifted{
      options.max_depth, svo::Device::CPU, options.root_bounds, original.nodes(),
      original.leaf_payload_indices(), shifted_specs};
  shifted.validate();

  const auto shifted_adjacency = svo::build_voxel_adjacency(shifted);
  require(
      shifted_adjacency.topology_signature() != original_adjacency.topology_signature(),
      "Octree8 signature should reflect leaf spec geometry changes");
  require(shifted_adjacency.num_edges() == 1, "packed leaves should still supply the interface");
  require_close(
      shifted_adjacency.weights()[0], 0.125, 0.0,
      "Octree8 edge weight should use the leaf spec center distance");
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

void test_wide4_mixed_depth_parity() {
  svo::BuildOptions options;
  options.max_depth = 4;
  options.root_bounds = {glm::vec3{-2.0f, -4.0f, -8.0f}, glm::vec3{14.0f, 28.0f, 56.0f}};
  const svo::Octree octree8 = svo::Octree::from_leaf_specs_cpu(
      {
          {{0, 0, 0}, 2, 8u},
          {{0, 8, 0}, 2, 9u},
          {{4, 0, 0}, 4, 2u},
          {{4, 1, 0}, 4, 7u},
          {{4, 0, 1}, 4, 4u},
          {{4, 1, 1}, 4, 6u},
          {{0, 7, 0}, 4, 5u},
          {{11, 14, 14}, 4, 3u},
          {{11, 15, 15}, 4, 11u},
          {{12, 15, 15}, 4, 1u},
          {{13, 15, 15}, 4, 1u},
      },
      options);

  // The voxel builder emits only fixed-depth Wide4 leaves. Packed descriptors also
  // support a node with both coarse leaves and internal children.
  const auto bit = [](int slot) { return std::uint64_t{1} << slot; };
  const auto leaves = [](std::uint64_t mask, std::uint32_t payload_base) {
    return svo::WideNodeDescriptor::pack(mask, mask, 0, payload_base);
  };
  const auto coarse = bit(0) | bit(8);
  const svo::Octree wide4{
      options.max_depth,
      svo::Device::CPU,
      options.root_bounds,
      svo::BranchingMode::Wide4,
      {},
      {
          svo::WideNodeDescriptor::pack(coarse | bit(1) | bit(4) | bit(62) | bit(63), coarse, 1, 0),
          leaves(bit(0) | bit(4) | bit(16) | bit(20), 2),
          leaves(bit(12), 6),
          leaves(bit(43) | bit(63), 7),
          leaves(bit(60) | bit(61), 9),
      },
      {8, 9, 2, 7, 4, 6, 5, 3, 11, 1, 1}};
  wide4.validate();

  using Edge = std::tuple<std::uint32_t, std::uint32_t, std::uint8_t>;
  const std::map<Edge, double> expected{
      {{8, 2, 0}, 3.2},
      {{8, 7, 0}, 3.2},
      {{8, 4, 0}, 3.2},
      {{8, 6, 0}, 3.2},
      {{2, 7, 1}, 2.0},
      {{4, 6, 1}, 2.0},
      {{2, 4, 2}, 0.5},
      {{7, 6, 2}, 0.5},
      {{5, 9, 1}, 0.8},
      {{11, 1, 0}, 8.0},
  };
  const auto binary = svo::build_voxel_adjacency(octree8);
  const auto wide = svo::build_voxel_adjacency(wide4);
  for (const svo::VoxelAdjacency* adjacency : {&binary, &wide}) {
    require(adjacency->num_leaves() == 11, "adjacency should count geometric leaves");
    require(adjacency->minimum_payload_rows() == 12, "adjacency should use remapped payload rows");
    auto remaining = expected;
    for (std::size_t index = 0; index < adjacency->num_edges(); ++index) {
      const Edge edge{
          adjacency->sources()[index], adjacency->destinations()[index], adjacency->axes()[index]};
      const auto found = remaining.find(edge);
      require(found != remaining.end(), "unexpected or duplicate directed payload edge");
      require_close(adjacency->weights()[index], found->second, 1e-6, "anisotropic face weight");
      remaining.erase(found);
    }
    require(remaining.empty(), "missing expected face edges");
  }

  const std::vector<double> values{0.0, 0.7, 0.2, 0.1, 0.4, 0.9, 0.1, 0.5, 0.3, 1.2, 0.0, 0.8};
  svo::VoxelLossOptions loss_options;
  loss_options.penalty = svo::VoxelPenalty::Huber;
  loss_options.huber_delta = 0.25f;
  loss_options.axis_weights[1] = 0.5f;
  const auto loss = [&](const svo::VoxelAdjacency& adjacency) {
    return svo::voxel_neighbor_loss_double(
        adjacency, values.data(), values.size(), 1, nullptr, loss_options);
  };
  require_close(loss(wide), loss(binary), 1e-12, "exact loss should agree across branching modes");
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

void test_zero_axis_weights() {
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
}

}  // namespace

int main() {
  test_empty_single_and_sparse_trees();
  test_dense_depth_one_edges();
  test_mixed_depth_interface();
  test_octree8_leaf_spec_compatibility();
  test_anisotropic_root_weight();
  test_wide4_mixed_depth_parity();
  test_loss_penalties_reductions_and_importance();
  test_zero_axis_weights();
  return 0;
}
