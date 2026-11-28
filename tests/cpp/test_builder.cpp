#include <svo/Builder.hpp>
#include <svo/Error.hpp>
#include <svo/Octree.hpp>
#include <svo/Query.hpp>

#include <glm/ext/vector_int3.hpp>

#include <cstdint>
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

void require_validation_error(
    const std::vector<glm::ivec3>& coordinates,
    const svo::BuildOptions& options,
    const std::string& expected_substring) {
  try {
    (void)svo::Octree::from_voxels_cpu(coordinates, options);
    std::cerr << "expected validation error containing: " << expected_substring << '\n';
    std::exit(1);
  } catch (const svo::ValidationError& error) {
    require(
        std::string(error.what()).find(expected_substring) != std::string::npos,
        "unexpected validation error: " + std::string(error.what()));
  }
}

void require_uniform_leaves(
    const svo::Octree& octree,
    const std::vector<glm::ivec3>& coordinates,
    const std::vector<std::uint32_t>& payload_indices) {
  require(octree.leaf_payload_indices() == payload_indices, "unexpected uniform payload order");
  require(octree.leaf_specs().size() == coordinates.size(), "unexpected uniform leaf count");
  for (std::size_t index = 0; index < coordinates.size(); ++index) {
    const svo::LeafSpec& spec = octree.leaf_specs()[index];
    require(
        spec.coord_min == coordinates[index] && spec.depth == octree.max_depth() &&
            spec.payload_index == payload_indices[index],
        "uniform leaf spec does not match its expected leaf ID");
  }
}

}  // namespace

int main() {
  {
    svo::BuildOptions options;
    options.max_depth = 3;

    const svo::Octree octree = svo::Octree::from_voxels_cpu({}, options);
    require(octree.num_nodes() == 0, "empty input should produce zero nodes");
    require(octree.num_leaves() == 0, "empty input should produce zero leaves");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 1;

    const svo::Octree octree = svo::Octree::from_voxels_cpu({glm::ivec3{1, 0, 1}}, options);
    require(octree.num_nodes() == 1, "single voxel at depth 1 should produce one root node");
    require(octree.num_leaves() == 1, "single voxel should produce one leaf");
    require(octree.leaf_payload_indices() == std::vector<std::uint32_t>{0u}, "single leaf payload index should be zero");

    const svo::NodeDescriptor root = octree.nodes().front();
    require(root.child_mask() == 0b00100000u, "single voxel child bit is incorrect");
    require(root.leaf_mask() == 0b00100000u, "single voxel leaf bit is incorrect");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 1;

    const svo::Octree octree =
        svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}, glm::ivec3{1, 0, 0}}, options);
    require(octree.num_nodes() == 1, "sibling voxels at depth 1 should still fit in the root node");
    require(octree.num_leaves() == 2, "two occupied voxels should produce two leaves");
    require(
        octree.nodes().front().child_mask() == 0b00000011u,
        "sibling voxels should occupy child bits 0 and 1");
    require(
        octree.nodes().front().leaf_mask() == 0b00000011u,
        "sibling voxels at max depth should be marked as leaves");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;

    const svo::Octree octree =
        svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}, glm::ivec3{3, 3, 3}}, options);
    require(octree.num_nodes() == 3, "different root branches should produce root plus two child nodes");
    require(octree.num_leaves() == 2, "two voxels in different branches should still produce two leaves");
    require(
        octree.nodes().front().child_mask() == 0b10000001u,
        "root should reference child octants 0 and 7");
    require(octree.nodes().front().leaf_mask() == 0u, "non-terminal root should have no direct leaves");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;
    options.branching = svo::BranchingMode::Wide4;

    const svo::Octree octree =
        svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}, glm::ivec3{3, 3, 3}}, options);
    require(octree.branching() == svo::BranchingMode::Wide4, "wide tree should report wide4 branching");
    require(octree.nodes().empty(), "wide tree should not populate octree8 nodes");
    require(octree.wide_nodes().size() == 1, "depth 2 wide tree should fit in one root node");
    require(octree.num_nodes() == 1, "wide num_nodes should report wide node count");
    require(octree.num_leaves() == 2, "wide tree should keep two leaves");
    require(octree.wide_nodes().front().child_mask() == ((1ull << 0) | (1ull << 63)), "wide root child mask");
    require(octree.wide_nodes().front().leaf_mask() == ((1ull << 0) | (1ull << 63)), "wide root leaf mask");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 4;
    options.branching = svo::BranchingMode::Wide4;

    const svo::Octree wide = svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}, glm::ivec3{15, 15, 15}}, options);
    options.branching = svo::BranchingMode::Octree8;
    const svo::Octree octree = svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}, glm::ivec3{15, 15, 15}}, options);
    require(wide.num_nodes() < octree.num_nodes(), "wide nodes should reduce traversal node count for separated voxels");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 3;
    options.branching = svo::BranchingMode::Wide4;
    require_validation_error({glm::ivec3{0, 0, 0}}, options, "even max_depth");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;

    const svo::Octree octree = svo::Octree::from_voxels_cpu(
        {glm::ivec3{1, 1, 1}, glm::ivec3{1, 1, 1}, glm::ivec3{1, 1, 1}},
        options);
    require(octree.num_leaves() == 1, "duplicate voxels must be deduplicated");
    require(
        octree.leaf_payload_indices() == std::vector<std::uint32_t>{0u},
        "deduplicated tree should keep stable payload indexing");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 3;
    require_validation_error({glm::ivec3{-1, 0, 0}}, options, "non-negative");
    require_validation_error({glm::ivec3{8, 0, 0}}, options, "inside [0, 2^max_depth)");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 0;

    const svo::Octree octree = svo::Octree::from_voxels_cpu({glm::ivec3{0, 0, 0}}, options);
    require(octree.num_nodes() == 1, "max_depth=0 should produce a single descriptor");
    require(octree.num_leaves() == 1, "max_depth=0 should produce one leaf");
    require(
        octree.nodes().front().child_mask() == 0b00000001u &&
            octree.nodes().front().leaf_mask() == 0b00000001u,
        "max_depth=0 uses the reserved root-leaf descriptor convention");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;

    const std::vector<glm::ivec3> coordinates{
        glm::ivec3{3, 3, 3},
        glm::ivec3{0, 0, 0},
        glm::ivec3{2, 1, 0},
    };
    const std::vector<std::uint32_t> payload_indices{42u, 7u, 99u};
    const svo::Octree octree = svo::Octree::from_voxels_cpu(coordinates, payload_indices, options);

    require(octree.num_leaves() == 3, "custom payload tree should keep three leaves");
    require(
        octree.leaf_payload_indices() == std::vector<std::uint32_t>{7u, 99u, 42u},
        "custom payload indices should follow deterministic leaf order");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;

    const svo::Octree octree = svo::Octree::from_voxels_cpu(
        {glm::ivec3{1, 1, 1}, glm::ivec3{1, 1, 1}},
        {5u, 5u},
        options);
    require(octree.num_leaves() == 1, "matching duplicate payload indices should deduplicate");
    require(
        octree.leaf_payload_indices() == std::vector<std::uint32_t>{5u},
        "deduplicated custom payload index should be preserved");

    try {
      (void)svo::Octree::from_voxels_cpu(
          {glm::ivec3{1, 1, 1}, glm::ivec3{1, 1, 1}},
          {5u, 6u},
          options);
      std::cerr << "expected conflicting duplicate payload indices to fail\n";
      return 1;
    } catch (const svo::ValidationError& error) {
      require(
          std::string(error.what()).find("matching payload indices") != std::string::npos,
          "unexpected duplicate payload validation error");
    }

    try {
      (void)svo::Octree::from_voxels_cpu(
          {glm::ivec3{0, 0, 0}},
          {1u, 2u},
          options);
      std::cerr << "expected payload index length mismatch to fail\n";
      return 1;
    } catch (const svo::ValidationError& error) {
      require(
          std::string(error.what()).find("same length") != std::string::npos,
          "unexpected payload length validation error");
    }
  }

  {
    svo::BuildOptions options;
    options.max_depth = 3;

    const std::vector<svo::LeafSpec> specs{
        svo::LeafSpec{glm::ivec3{0, 0, 0}, 1, 0u},
        svo::LeafSpec{glm::ivec3{4, 4, 4}, 3, 1u},
    };
    const svo::Octree octree = svo::Octree::from_leaf_specs_cpu(specs, options);
    require(octree.num_leaves() == 2, "variable-depth leaf specs should produce two leaves");
    require(octree.leaf_specs().size() == 2, "leaf specs should be stored in leaf order");
    require(octree.leaf_specs()[0].depth == 1, "first variable leaf should preserve depth");
    require(octree.leaf_specs()[1].depth == 3, "second variable leaf should preserve depth");
  }

  {
    svo::BuildOptions options;
    options.max_depth = 3;
    try {
      (void)svo::Octree::from_leaf_specs_cpu(
          {
              svo::LeafSpec{glm::ivec3{0, 0, 0}, 1, 0u},
              svo::LeafSpec{glm::ivec3{1, 1, 1}, 3, 1u},
          },
          options);
      std::cerr << "expected overlapping leaf specs to fail\n";
      return 1;
    } catch (const svo::ValidationError& error) {
      require(
          std::string(error.what()).find("overlap") != std::string::npos,
          "unexpected overlap validation error");
    }

    try {
      (void)svo::Octree::from_leaf_specs_cpu({svo::LeafSpec{glm::ivec3{1, 0, 0}, 1, 0u}}, options);
      std::cerr << "expected unaligned leaf spec to fail\n";
      return 1;
    } catch (const svo::ValidationError& error) {
      require(
          std::string(error.what()).find("aligned") != std::string::npos,
          "unexpected alignment validation error");
    }
  }

  {
    svo::BuildOptions options;
    options.max_depth = 3;

    const std::vector<glm::ivec3> coordinates{
        glm::ivec3{7, 7, 7},
        glm::ivec3{0, 0, 0},
        glm::ivec3{3, 1, 4},
        glm::ivec3{3, 1, 4},
    };

    const svo::Octree tree_a = svo::Octree::from_voxels_cpu(coordinates, options);
    const svo::Octree tree_b = svo::Octree::from_voxels_cpu(coordinates, options);

    require(tree_a.num_nodes() == tree_b.num_nodes(), "build output must be deterministic");
    require(tree_a.leaf_payload_indices() == tree_b.leaf_payload_indices(), "payload ordering must be deterministic");

    for (std::size_t index = 0; index < tree_a.nodes().size(); ++index) {
      require(
          tree_a.nodes()[index].bits() == tree_b.nodes()[index].bits(),
          "descriptor bits must be deterministic");
    }
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;

    const svo::Octree octree = svo::Octree::from_voxels_cpu(
        {{0, 2, 0}, {0, 0, 1}, {3, 0, 0}, {1, 0, 0}, {0, 2, 0}},
        {41u, 31u, 21u, 11u, 41u},
        options);
    const std::vector<glm::ivec3> ordered{{1, 0, 0}, {0, 0, 1}, {3, 0, 0}, {0, 2, 0}};
    require_uniform_leaves(octree, ordered, {11u, 31u, 21u, 41u});

    const std::vector<svo::NodeDescriptor> descriptors{
        svo::NodeDescriptor::pack(0b00000111u, 0u, 1u, 0u),
        svo::NodeDescriptor::pack(0b00010010u, 0b00010010u, 0u, 0u),
        svo::NodeDescriptor::pack(0b00000010u, 0b00000010u, 0u, 2u),
        svo::NodeDescriptor::pack(0b00000001u, 0b00000001u, 0u, 3u),
    };
    const svo::Octree identity = svo::Octree::from_voxels_cpu(ordered, options);
    require_uniform_leaves(identity, ordered, {0u, 1u, 2u, 3u});
    require(
        octree.nodes().size() == descriptors.size() && identity.nodes().size() == descriptors.size(),
        "unexpected descriptor count");
    for (std::size_t index = 0; index < descriptors.size(); ++index) {
      require(octree.nodes()[index].bits() == descriptors[index].bits(), "unexpected packed descriptor");
      require(identity.nodes()[index].bits() == descriptors[index].bits(), "payloads changed topology");
    }

    const std::vector<glm::vec3> points{{0.125f, 0.625f, 0.125f}, {0.375f, 0.125f, 0.125f}};
    require(svo::query_points(octree, points) == std::vector<std::int32_t>{3, 0}, "unexpected leaf IDs");
    require(svo::query_payload_indices(octree, points) == std::vector<std::int32_t>{41, 11}, "unexpected payload IDs");
  }

  {
    for (const int max_depth : {21, 22, 30}) {
      svo::BuildOptions options;
      options.max_depth = max_depth;
      const int upper = (1 << max_depth) - 1;
      const int boundary = 1 << (max_depth == 21 ? 20 : 21);
      const glm::ivec3 x_boundary{boundary, 0, 0};
      const glm::ivec3 z_below_boundary{0, 0, boundary - 1};
      const svo::Octree octree = svo::Octree::from_voxels_cpu(
          {{upper, upper, upper}, x_boundary, z_below_boundary, {0, 0, 0}},
          {101u, 202u, 303u, 404u},
          options);
      require_uniform_leaves(octree, {{0, 0, 0}, z_below_boundary, x_boundary, {upper, upper, upper}},
                             {404u, 303u, 202u, 101u});
    }
  }

  {
    svo::BuildOptions options;
    options.max_depth = 2;
    const svo::Octree octree = svo::Octree::from_leaf_specs_cpu(
        {{{0, 0, 1}, 2, 90u}, {{2, 0, 0}, 1, 80u}, {{1, 0, 0}, 2, 70u}}, options);
    require(
        octree.leaf_payload_indices() == std::vector<std::uint32_t>{80u, 70u, 90u},
        "mixed-depth leaves must preserve direct-leaf-first payload order");
    require(octree.nodes().front().leaf_mask() == 0b00000010u, "unexpected mixed-depth root leaf mask");
  }

  return 0;
}
