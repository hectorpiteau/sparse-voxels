#include "page_offsets.hpp"

#include <svo/Error.hpp>
#include <svo/Query.hpp>
#include <svo/Serialization.hpp>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using svo::NodeDescriptor;
using svo::experiment::AbsoluteDescriptor;
using svo::experiment::PageLocalDescriptors;

void require(bool ok, std::string_view message) {
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

template <typename Exception, typename Function>
void require_throws(Function action, std::string_view message) {
  try {
    action();
  } catch (const Exception&) {
    return;
  }
  require(false, message);
}

void check_packed_roundtrip(const svo::Octree& tree) {
  const auto encoded = PageLocalDescriptors::encode(tree.nodes(), tree.num_leaves());
  const auto decoded = encoded.to_packed();
  require(decoded.size() == tree.nodes().size(), "descriptor count changed");
  for (std::size_t i = 0; i < decoded.size(); ++i) {
    require(decoded[i].bits() == tree.nodes()[i].bits(), "packed bits changed");
    require(encoded.at(i) == AbsoluteDescriptor::from_packed(tree.nodes()[i]), "random access changed fields");
  }

  const svo::Octree restored{tree.max_depth(), tree.device(), tree.root_bounds(),
                            decoded, tree.leaf_payload_indices(), tree.leaf_specs()};
  restored.validate();
  std::vector<glm::vec3> points;
  const auto extent = tree.root_bounds()[1] - tree.root_bounds()[0];
  for (const auto& leaf : tree.leaf_specs()) {
    const float half_cell = 0.5f * static_cast<float>(1u << (tree.max_depth() - leaf.depth));
    const auto relative = (glm::vec3(leaf.coord_min) + half_cell) / static_cast<float>(1u << tree.max_depth());
    points.push_back(tree.root_bounds()[0] + extent * relative);
    if (points.size() == 1024) {
      break;
    }
  }
  points.push_back(tree.root_bounds()[0] - extent);
  require(svo::query_points(tree, points) == svo::query_points(restored, points), "leaf IDs changed");
  require(svo::query_payload_indices(tree, points) == svo::query_payload_indices(restored, points),
          "payload indices changed");
}

void test_roundtrip() {
  const svo::Octree empty;
  const auto encoded = PageLocalDescriptors::encode(empty.nodes(), 0);
  const auto storage = encoded.storage();
  require(storage.records == 0 && storage.pages == 0 && storage.escapes == 0, "empty codec allocated arrays");
  require(encoded.to_packed().empty(), "empty descriptor roundtrip failed");
  require_throws<std::out_of_range>([&] { (void)encoded.at(0); }, "empty lookup accepted");

  check_packed_roundtrip(svo::Octree::from_voxels_cpu({{0, 0, 0}}, {42u}, {}));
  svo::BuildOptions options;
  options.max_depth = 4;
  const auto mixed = svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 1, 42}, {{8, 0, 0}, 2, 42}, {{12, 0, 0}, 3, 71}, {{14, 0, 0}, 4, 7}}, options);
  require(mixed.nodes()[0].leaf_mask() != 0 && mixed.nodes()[0].internal_child_mask() != 0,
          "fixture must contain both kinds of child");
  check_packed_roundtrip(mixed);
}

void test_pages_and_escapes() {
  constexpr auto page = PageLocalDescriptors::kNodesPerPage;
  constexpr std::uint32_t last = NodeDescriptor::kPayloadBaseMask;
  std::vector<NodeDescriptor> nodes(page + 3);
  nodes[0] = NodeDescriptor::pack(0x07, 0x04, page - 1, last);
  nodes[1] = NodeDescriptor::pack(0x03, 0x03, 0, last - 32'768);
  nodes[2] = NodeDescriptor::pack(0x01, 0x01, page + 3, 0);  // Inactive one-past-end child base.
  nodes[page - 1] = NodeDescriptor::pack(0xff, 0xff, 0, last - 7);  // Eight leaves ending at the bound.
  nodes[page] = NodeDescriptor::pack(0x01, 0x01, 0, 2);
  nodes[page + 1] = NodeDescriptor::pack(0x01, 0x01, 0, 32'769); // Largest near delta.
  nodes[page + 2] = NodeDescriptor::pack(0x01, 0x01, 0, 32'770); // First escaping delta.

  const auto encoded = PageLocalDescriptors::encode(nodes, static_cast<std::size_t>(last) + 1);
  require(encoded.storage().records == nodes.size() * 6, "records must occupy six bytes");
  require(encoded.storage().pages == 24, "two page entries must occupy 24 bytes");
  require(encoded.storage().escapes == 12 && encoded.child_escapes() == 0,
          "both backwards deltas and the first over-limit forward delta must escape");
  require(encoded.at(0).child_base == page - 1 && encoded.at(0).child_base + 1 == page,
          "a child span must cross pages without remapping");
  require_throws<std::out_of_range>([&] { (void)encoded.at(nodes.size()); }, "one-past-end lookup accepted");
  const auto rebuilt = encoded.to_packed();
  for (std::size_t i = 0; i < rebuilt.size(); ++i) {
    require(rebuilt[i].bits() == nodes[i].bits(), "cross-page reconstruction changed bits");
  }
}

void test_deep_escape_table() {
  constexpr auto page = PageLocalDescriptors::kNodesPerPage;
  std::vector<AbsoluteDescriptor> nodes(2 * page);
  for (std::size_t start : {std::size_t{0}, page}) {
    nodes[start] = {3, 2, 400, 60'000};
    for (std::size_t offset = 1; offset < page; ++offset) {
      const auto base = static_cast<std::uint32_t>(offset);
      nodes[start + offset] = {3, 2, base, base + static_cast<std::uint32_t>(start)};
    }
  }

  const auto encoded = PageLocalDescriptors::encode(nodes, 60'001);
  require(encoded.child_escapes() == 2 * (page - 1), "child escapes were lost");
  require(encoded.payload_escapes() == 2 * (page - 1), "payload escapes were lost");
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    require(encoded.at(i) == nodes[i], "page overflow offsets or high escape slots were decoded incorrectly");
  }
}

void test_real_crossing_span() {
  svo::BuildOptions options;
  options.max_depth = 4;
  std::vector<glm::ivec3> coords;
  for (int x = 0; x < 16; ++x) {
    for (int y = 0; y < 16; ++y) {
      for (int z = 0; z < 16; ++z) {
        coords.emplace_back(x, y, z);
      }
    }
  }
  const auto tree = svo::Octree::from_voxels_cpu(coords, options);
  bool crosses = false;
  constexpr auto page = PageLocalDescriptors::kNodesPerPage;
  for (const auto node : tree.nodes()) {
    if (node.internal_child_mask() == 0xff && node.child_base() % page + 8 > page) {
      crosses = true;
    }
  }
  require(crosses, "dense tree did not exercise a real crossing child span");
  check_packed_roundtrip(tree);
}

void test_wide_and_invalid() {
  constexpr auto last = std::numeric_limits<std::uint32_t>::max();
  const std::vector<AbsoluteDescriptor> nodes{{1, 1, 0, 1}, {0xff, 0xff, 2, last - 7}, {1, 1, 0, last}};
  const auto encoded = PageLocalDescriptors::encode(nodes, static_cast<std::size_t>(last) + 1);
  require(encoded.storage().escapes == 8, "two high payload bases must escape");
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    require(encoded.at(i) == nodes[i], "32-bit field changed");
  }
  require_throws<svo::ValidationError>([&] { (void)encoded.to_packed(); }, "packing truncated wide field");

  auto reject = [](AbsoluteDescriptor descriptor, std::size_t leaves) {
    const std::vector<AbsoluteDescriptor> invalid{descriptor};
    require_throws<svo::ValidationError>([&] { (void)PageLocalDescriptors::encode(invalid, leaves); },
                                         "invalid mask or span accepted");
  };
  reject({0x01, 0x02, 0, 0}, 2);
  reject({0x03, 0x00, 0, 0}, 0);
  reject({0x01, 0x00, last, 0}, 0);
  reject({0x00, 0x00, 2, 0}, 0);
  reject({0x01, 0x01, 0, last}, last);
  reject({0xff, 0xff, 0, last}, static_cast<std::size_t>(last) + 1);
  reject({0x00, 0x00, 0, 3}, 2);
  reject({0x01, 0x01, 0, 0}, static_cast<std::size_t>(last) + 2);
  const std::vector<NodeDescriptor> empty;
  require_throws<svo::ValidationError>([&] { (void)PageLocalDescriptors::encode(empty, 1); },
                                       "empty descriptors with nonempty leaves accepted");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) {
    const auto scene = svo::load_svo(argv[1]);
    require(scene.tree.branching() == svo::BranchingMode::Octree8 && scene.tree.num_nodes() > 0,
            "saved test scene must be a nonempty Octree8");
    check_packed_roundtrip(scene.tree);
    return 0;
  }
  test_roundtrip();
  test_pages_and_escapes();
  test_deep_escape_table();
  test_real_crossing_span();
  test_wide_and_invalid();
}
