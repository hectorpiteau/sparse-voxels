#include "page_offsets.hpp"

#include <svo/Error.hpp>
#include <svo/Serialization.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_set>

namespace {

using svo::NodeDescriptor;
using svo::experiment::AbsoluteDescriptor;
using svo::experiment::PageLocalDescriptors;
using Clock = std::chrono::steady_clock;

constexpr int kWarmups = 2;
constexpr int kSamples = 11;

struct SharedStorage {
  std::size_t leaf_indices = 0;
  std::size_t leaf_specs = 0;
  std::size_t attributes = 0;
};

struct Capacity {
  std::uint32_t max_child_base = 0;
  std::uint32_t max_payload_base = 0;
  std::size_t child_bases_over_24 = 0;
  std::size_t payload_bases_over_24 = 0;
  std::size_t crossing_spans = 0;
};

AbsoluteDescriptor fields(NodeDescriptor descriptor) {
  return AbsoluteDescriptor::from_packed(descriptor);
}

AbsoluteDescriptor fields(AbsoluteDescriptor descriptor) {
  return descriptor;
}

template <typename Func>
double ns_per_descriptor(std::size_t size, int repeats, Func operation) {
  const auto start = Clock::now();
  for (int i = 0; i < repeats; ++i) {
    operation();
  }
  return std::chrono::duration<double, std::nano>(Clock::now() - start).count() /
         static_cast<double>(size * repeats);
}

template <typename Baseline, typename Derived>
void paired(std::ostream& raw, std::string_view scene, std::string_view operation,
            std::size_t size, int repeats, Baseline baseline, Derived derived) {
  for (int i = -kWarmups; i < kSamples; ++i) {
    double before;
    double after;
    const bool baseline_first = i % 2 == 0;
    if (baseline_first) {
      before = ns_per_descriptor(size, repeats, baseline);
      after = ns_per_descriptor(size, repeats, derived);
    } else {
      after = ns_per_descriptor(size, repeats, derived);
      before = ns_per_descriptor(size, repeats, baseline);
    }
    raw << scene << ',' << operation << ',' << i << ',' << (i < 0) << ','
        << (baseline_first ? "baseline" : "derived") << ',' << repeats << ',' << size << ','
        << before << ',' << after << '\n';
  }
}

// Make constructed buffers and checksums observable for GCC/Clang.
template <typename T>
void observe(const T& value) {
  asm volatile("" : : "g"(&value) : "memory");
}

std::uint64_t sum_fields(AbsoluteDescriptor descriptor) {
  return std::uint64_t{descriptor.child_base} + descriptor.payload_base +
         descriptor.child_mask + descriptor.leaf_mask;
}

template <typename Descriptor>
void benchmark(std::ostream& raw, std::ostream& memory, std::string_view name,
               const std::vector<Descriptor>& nodes, std::size_t leaves, SharedStorage shared) {
  const auto encoded = PageLocalDescriptors::encode(nodes, leaves);
  const auto storage = encoded.storage();
  const auto baseline = std::vector<Descriptor>(nodes);
  Capacity capacity;
  std::uint64_t expected_sum = 0;
  for (std::size_t i = 0; i < baseline.size(); ++i) {
    const auto descriptor = fields(baseline[i]);
    if (encoded.at(i) != descriptor) {
      throw std::runtime_error("page-local reconstruction mismatch");
    }
    expected_sum += sum_fields(descriptor);
    capacity.max_child_base = std::max(capacity.max_child_base, descriptor.child_base);
    capacity.max_payload_base = std::max(capacity.max_payload_base, descriptor.payload_base);
    capacity.child_bases_over_24 += descriptor.child_base > NodeDescriptor::kChildBaseMask;
    capacity.payload_bases_over_24 += descriptor.payload_base > NodeDescriptor::kPayloadBaseMask;
    const auto child_count = std::popcount(static_cast<std::uint8_t>(descriptor.child_mask & ~descriptor.leaf_mask));
    constexpr auto page_size = PageLocalDescriptors::kNodesPerPage;
    if (child_count > 0 && descriptor.child_base % page_size + child_count > page_size) {
      ++capacity.crossing_spans;
    }
  }

  memory << name << ',' << (sizeof(Descriptor) == 8 ? "packed24" : "absolute32") << ','
         << baseline.size() << ',' << leaves << ',' << capacity.max_child_base << ',' << capacity.max_payload_base
         << ',' << capacity.child_bases_over_24 << ',' << capacity.payload_bases_over_24
         << ',' << capacity.crossing_spans << ',' << expected_sum << ','
         << baseline.capacity() * sizeof(Descriptor) << ',' << sizeof(baseline) << ','
         << storage.records << ',' << storage.pages << ',' << storage.escapes << ',' << sizeof(encoded) << ','
         << encoded.child_escapes() << ',' << encoded.payload_escapes() << ','
         << shared.leaf_indices << ',' << shared.leaf_specs << ',' << shared.attributes << '\n';

  const int repeats = baseline.size() >= 1'000'000 ? 2 : 12;
  const auto copy = [&] {
    const auto result = std::vector<Descriptor>(baseline);
    observe(result);
  };
  paired(raw, name, "encode_vs_copy", baseline.size(), repeats, copy, [&] {
    const auto result = PageLocalDescriptors::encode(baseline, leaves);
    observe(result);
  });
  if constexpr (std::is_same_v<Descriptor, NodeDescriptor>) {
    for (std::size_t i = 0; const auto node : encoded.to_packed()) {
      if (node.bits() != baseline[i++].bits()) {
        throw std::runtime_error("bulk packed reconstruction mismatch");
      }
    }
    paired(raw, name, "materialize_v1_vs_copy", baseline.size(), repeats, copy, [&] {
      const auto result = encoded.to_packed();
      observe(result);
    });
  }

  std::vector<std::uint32_t> order(baseline.size());
  std::iota(order.begin(), order.end(), 0u);
  const auto scan = [&](const auto& get) {
    std::uint64_t sum = 0;
    for (const auto index : order) {
      sum += sum_fields(get(index));
    }
    observe(sum);
    return sum;
  };
  const auto read_absolute = [&](std::size_t i) { return fields(baseline[i]); };
  const auto read_local = [&](std::size_t i) { return encoded[i]; };
  const auto time_reads = [&](std::string_view label) {
    if (scan(read_absolute) != expected_sum || scan(read_local) != expected_sum) {
      throw std::runtime_error("scan checksum mismatch");
    }
    paired(raw, name, label, baseline.size(), repeats,
           [&] { scan(read_absolute); }, [&] { scan(read_local); });
  };
  time_reads("sequential_decode");
  std::mt19937 shuffle(94731);
  std::shuffle(order.begin(), order.end(), shuffle);
  time_reads("shuffled_decode");
}

svo::Octree dense_tree() {
  svo::BuildOptions options;
  options.max_depth = 6;
  constexpr int side = 1 << 6;
  std::vector<glm::ivec3> coords;
  coords.reserve(side * side * side);
  for (int x = 0; x < side; ++x) {
    for (int y = 0; y < side; ++y) {
      for (int z = 0; z < side; ++z) {
        coords.emplace_back(x, y, z);
      }
    }
  }
  return svo::Octree::from_voxels_cpu(coords, options);
}

svo::Octree sparse_tree() {
  svo::BuildOptions options;
  options.max_depth = 9;
  std::mt19937 random(29231);
  std::unordered_set<std::uint32_t> used;
  std::vector<glm::ivec3> coords;
  coords.reserve(65'536);
  while (coords.size() < 65'536) {
    const auto bits = static_cast<std::uint32_t>(random()) & ((1u << 27) - 1);
    if (used.insert(bits).second) {
      coords.emplace_back(bits & 511, (bits >> 9) & 511, bits >> 18);
    }
  }
  return svo::Octree::from_voxels_cpu(coords, options);
}

void emit_dense(std::vector<AbsoluteDescriptor>& nodes, std::size_t index, int depth, std::uint32_t& leaf_count) {
  if (depth == 1) {
    nodes[index] = {0xff, 0xff, 0, leaf_count};
    leaf_count += 8;
    return;
  }
  const auto first_child = static_cast<std::uint32_t>(nodes.size());
  nodes[index] = {0xff, 0, first_child, 0};
  nodes.resize(nodes.size() + 8);
  for (std::size_t i = 0; i < 8; ++i) {
    emit_dense(nodes, first_child + i, depth - 1, leaf_count);
  }
}

void benchmark_capacity(std::ostream& raw, std::ostream& memory) {
  // The first octant of a depth-nine tree is dense. The second holds one leaf.
  // Only the descriptor topology is materialized for this capacity experiment.
  constexpr std::uint32_t dense_leaves = 1u << 24;
  std::vector<AbsoluteDescriptor> nodes;
  nodes.reserve((dense_leaves - 1) / 7 + 2);
  nodes.resize(3);
  nodes[0] = {0x03, 0, 1, 0};
  std::uint32_t leaves = 0;
  emit_dense(nodes, 1, 8, leaves);
  if (leaves != dense_leaves) {
    throw std::runtime_error("dense octant has unexpected size");
  }
  nodes[2] = {1, 1, 0, leaves++};
  {
    const auto encoded = PageLocalDescriptors::encode(nodes, leaves);
    if (encoded.at(2).payload_base != dense_leaves) {
      throw std::runtime_error("32-bit base failed to roundtrip");
    }
    bool packed_rejected = false;
    try {
      (void)encoded.to_packed();
    } catch (const svo::ValidationError&) {
      packed_rejected = true;
    }
    if (!packed_rejected) {
      throw std::runtime_error("wide scene unexpectedly fit in 24 bits");
    }
  }
  benchmark(raw, memory, "capacity", nodes, leaves, {});
}

void verify_stable_builder_capacity() {
  svo::BuildOptions options;
  options.max_depth = 9;
  constexpr int side = 1 << 8;
  std::vector<glm::ivec3> coords;
  coords.reserve(side * side * side + 1);
  for (int x = 0; x < side; ++x) {
    for (int y = 0; y < side; ++y) {
      for (int z = 0; z < side; ++z) {
        coords.emplace_back(x, y, z);
      }
    }
  }
  coords.emplace_back(side, 0, 0);
  try {
    (void)svo::Octree::from_voxels_cpu(coords, options);
  } catch (const svo::ValidationError& error) {
    if (std::string_view(error.what()) == "leaf count exceeds descriptor capacity") {
      std::cout << "Stable Octree8 builder rejected " << coords.size() << " unique leaves: " << error.what() << '\n';
      return;
    }
    throw;
  }
  throw std::runtime_error("stable builder unexpectedly accepted the capacity fixture");
}

void benchmark_tree(std::ostream& raw, std::ostream& memory, std::string_view name,
                    const svo::Octree& tree, std::size_t attributes = 0) {
  if (tree.branching() != svo::BranchingMode::Octree8 || tree.nodes().empty()) {
    throw std::runtime_error("benchmark requires a nonempty Octree8");
  }
  benchmark(raw, memory, name, tree.nodes(), tree.leaf_payload_indices().size(),
            {tree.leaf_payload_indices().capacity() * sizeof(std::uint32_t),
             tree.leaf_specs().capacity() * sizeof(svo::LeafSpec), attributes});
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error("usage: svo_page_offsets_benchmark LEGO.svo SAMPLES.csv STORAGE.csv");
    }
    std::ofstream raw(argv[2]);
    std::ofstream memory(argv[3]);
    raw.exceptions(std::ios::failbit | std::ios::badbit);
    memory.exceptions(std::ios::failbit | std::ios::badbit);
    raw << "scene,operation,pair,warmup,first,repeats,nodes,baseline_ns_per_node,derived_ns_per_node\n"
        << std::fixed << std::setprecision(6);
    memory << "scene,baseline,nodes,leaves,max_child_base,max_payload_base,child_over_24,payload_over_24,"
              "crossing_child_spans,checksum,baseline_buffer_bytes,baseline_object_bytes,record_bytes,page_bytes,"
              "escape_bytes,derived_object_bytes,child_escapes,payload_escapes,leaf_index_bytes,leaf_spec_bytes,"
              "attribute_data_bytes\n";
    benchmark_tree(raw, memory, "dense64", dense_tree());
    benchmark_tree(raw, memory, "sparse512", sparse_tree());
    const auto lego = svo::load_svo(argv[1]);
    std::size_t attributes = 0;
    for (const auto& array : lego.arrays) {
      attributes += array.data.capacity();
    }
    benchmark_tree(raw, memory, "lego", lego.tree, attributes);
    benchmark_capacity(raw, memory);
    raw.close();
    memory.close();
    verify_stable_builder_capacity();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
