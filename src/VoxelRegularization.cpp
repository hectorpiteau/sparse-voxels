#include <svo/VoxelRegularization.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

#include <svo/Error.hpp>

namespace svo {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

struct TraversalCell {
  enum class Kind {
    Missing,
    Leaf,
    Internal,
  };

  Kind kind = Kind::Missing;
  std::uint32_t index = 0;
  glm::ivec3 coord_min{};
  int size = 0;
};

struct AdjacencyLeaf {
  glm::ivec3 coord_min;
  int size;
  std::uint32_t payload_index;
};

std::uint64_t hash_bytes(std::uint64_t hash, const void* data, std::size_t size) noexcept {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
  return hash;
}

template <typename T>
std::uint64_t hash_value(std::uint64_t hash, const T& value) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  return hash_bytes(hash, &value, sizeof(T));
}

std::uint64_t topology_signature(const Octree& octree) noexcept {
  std::uint64_t hash = kFnvOffset;
  const int max_depth = octree.max_depth();
  hash = hash_value(hash, max_depth);
  for (const glm::vec3& bound : octree.root_bounds()) {
    hash = hash_value(hash, bound.x);
    hash = hash_value(hash, bound.y);
    hash = hash_value(hash, bound.z);
  }
  if (octree.branching() == BranchingMode::Wide4) {
    hash = hash_value(hash, octree.branching());
    hash = hash_value(hash, octree.num_nodes());
    for (const WideNodeDescriptor& descriptor : octree.wide_nodes()) {
      hash = hash_value(hash, descriptor.child_mask());
      hash = hash_value(hash, descriptor.leaf_mask());
      hash = hash_value(hash, descriptor.child_base());
      hash = hash_value(hash, descriptor.payload_base());
    }
    for (std::uint32_t payload : octree.leaf_payload_indices()) {
      hash = hash_value(hash, payload);
    }
    return hash;
  }
  for (const LeafSpec& spec : octree.leaf_specs()) {
    hash = hash_value(hash, spec.coord_min.x);
    hash = hash_value(hash, spec.coord_min.y);
    hash = hash_value(hash, spec.coord_min.z);
    hash = hash_value(hash, spec.depth);
    hash = hash_value(hash, spec.payload_index);
  }
  return hash;
}

std::uint32_t ranked_index(std::uint64_t mask, std::uint64_t child_bit) noexcept {
  return static_cast<std::uint32_t>(std::popcount(mask & (child_bit - 1u)));
}

template <typename Descriptor>
class AdjacencyBuilder {
  static constexpr int kChildBits = std::is_same_v<Descriptor, WideNodeDescriptor> ? 2 : 1;
  static constexpr int kSide = 1 << kChildBits;
  static constexpr int kCoordMask = kSide - 1;

 public:
  AdjacencyBuilder(const Octree& octree, const std::vector<Descriptor>& nodes)
      : octree_(octree),
        nodes_(nodes),
        grid_resolution_(std::uint64_t{1} << octree.max_depth()) {}

  VoxelAdjacency build() {
    if (!nodes_.empty() && octree_.num_leaves() > 1 && octree_.max_depth() > 0) {
      walk_internal(TraversalCell{
          TraversalCell::Kind::Internal, 0u, glm::ivec3{0}, static_cast<int>(grid_resolution_)});
    }
    return VoxelAdjacency{
        static_cast<std::size_t>(octree_.num_leaves()),
        topology_signature(octree_),
        std::move(sources_),
        std::move(destinations_),
        std::move(weights_),
        std::move(axes_)};
  }

 private:
  static TraversalCell child(const TraversalCell& parent, const Descriptor& descriptor, int index) {
    const std::uint64_t bit = std::uint64_t{1} << index;
    if ((descriptor.child_mask() & bit) == 0u) {
      return {};
    }

    const int child_size = parent.size / kSide;
    if (child_size == 0) {
      throw ValidationError("voxel adjacency encountered a child below the maximum tree depth");
    }
    const glm::ivec3 offset{
        index & kCoordMask,
        (index >> kChildBits) & kCoordMask,
        index >> (2 * kChildBits)};
    const glm::ivec3 child_coord = parent.coord_min + child_size * offset;

    if ((descriptor.leaf_mask() & bit) != 0u) {
      return TraversalCell{
          TraversalCell::Kind::Leaf,
          descriptor.payload_base() + ranked_index(descriptor.leaf_mask(), bit),
          child_coord,
          child_size};
    }

    return TraversalCell{
        TraversalCell::Kind::Internal,
        descriptor.child_base() + ranked_index(descriptor.internal_child_mask(), bit),
        child_coord,
        child_size};
  }

  void walk_internal(const TraversalCell& cell) {
    const Descriptor& descriptor = nodes_.at(cell.index);
    const std::uint64_t occupied = descriptor.child_mask();
    std::array<TraversalCell, kSide * kSide * kSide> children;
    for (std::uint64_t mask = occupied; mask != 0; mask &= mask - 1) {
      const int index = std::countr_zero(mask);
      TraversalCell& current = children[index];
      current = child(cell, descriptor, index);
      if (current.kind == TraversalCell::Kind::Internal) {
        walk_internal(current);
      }
    }

    // Strides follow the packed x, y, z coordinates. Visit positive-axis
    // neighbors once, in ascending slot order within each axis.
    for (int axis = 0; axis < 3; ++axis) {
      const int stride = 1 << (axis * kChildBits);
      const int axis_mask = kCoordMask * stride;
      for (std::uint64_t mask = occupied; mask != 0; mask &= mask - 1) {
        const int index = std::countr_zero(mask);
        if ((index & axis_mask) != axis_mask) {
          emit_interface(children[index], children[index + stride], axis);
        }
      }
    }
  }

  void emit_interface(const TraversalCell& lower, const TraversalCell& upper, int axis) {
    if (lower.kind == TraversalCell::Kind::Missing || upper.kind == TraversalCell::Kind::Missing) {
      return;
    }
    const bool lower_internal = lower.kind == TraversalCell::Kind::Internal;
    const bool upper_internal = upper.kind == TraversalCell::Kind::Internal;
    if (!lower_internal && !upper_internal) {
      emit_edge(lower, upper, axis);
      return;
    }

    const Descriptor* lower_node = lower_internal ? &nodes_.at(lower.index) : nullptr;
    const Descriptor* upper_node = upper_internal ? &nodes_.at(upper.index) : nullptr;
    const int first_axis = axis == 0 ? 1 : 0;
    const int second_axis = axis == 2 ? 1 : 2;
    const int lower_face = kCoordMask << (axis * kChildBits);
    for (int second = 0; second < kSide; ++second) {
      for (int first = 0; first < kSide; ++first) {
        const int tangential_index = (first << (first_axis * kChildBits)) |
            (second << (second_axis * kChildBits));
        emit_interface(
            lower_node ? child(lower, *lower_node, lower_face | tangential_index) : lower,
            upper_node ? child(upper, *upper_node, tangential_index) : upper,
            axis);
      }
    }
  }

  AdjacencyLeaf resolve_leaf(const TraversalCell& cell) const {
    if constexpr (std::is_same_v<Descriptor, NodeDescriptor>) {
      // Octree8 uses the same leaf metadata for both edges and the topology signature.
      const LeafSpec& spec = octree_.leaf_specs().at(cell.index);
      if (spec.depth < 0 || spec.depth > octree_.max_depth()) {
        throw ValidationError("voxel adjacency encountered a leaf spec outside the tree depth range");
      }
      return {spec.coord_min, 1 << (octree_.max_depth() - spec.depth), spec.payload_index};
    } else {
      return {cell.coord_min, cell.size, octree_.leaf_payload_indices().at(cell.index)};
    }
  }

  void emit_edge(const TraversalCell& lower_cell, const TraversalCell& upper_cell, int axis) {
    const AdjacencyLeaf lower = resolve_leaf(lower_cell);
    const AdjacencyLeaf upper = resolve_leaf(upper_cell);
    double area = 1.0;
    for (int candidate_axis = 0; candidate_axis < 3; ++candidate_axis) {
      if (candidate_axis == axis) {
        continue;
      }
      const std::int64_t lower_min = lower.coord_min[candidate_axis];
      const std::int64_t upper_min = upper.coord_min[candidate_axis];
      const std::int64_t overlap_min = std::max(lower_min, upper_min);
      const std::int64_t overlap_max = std::min(lower_min + lower.size, upper_min + upper.size);
      if (overlap_max <= overlap_min) {
        return;
      }
      const double world_scale =
          static_cast<double>(octree_.root_bounds()[1][candidate_axis] - octree_.root_bounds()[0][candidate_axis]) /
          static_cast<double>(grid_resolution_);
      area *= static_cast<double>(overlap_max - overlap_min) * world_scale;
    }

    const double axis_scale =
        static_cast<double>(octree_.root_bounds()[1][axis] - octree_.root_bounds()[0][axis]) /
        static_cast<double>(grid_resolution_);
    const double lower_center =
        static_cast<double>(lower.coord_min[axis]) + 0.5 * static_cast<double>(lower.size);
    const double upper_center =
        static_cast<double>(upper.coord_min[axis]) + 0.5 * static_cast<double>(upper.size);
    const double distance = std::abs(upper_center - lower_center) * axis_scale;
    if (!(distance > 0.0)) {
      throw ValidationError("voxel adjacency encountered a non-positive leaf center distance");
    }
    const double weight = area / distance;
    if (!std::isfinite(weight) || weight <= 0.0 ||
        weight > static_cast<double>(std::numeric_limits<float>::max())) {
      throw ValidationError("voxel adjacency weight is outside the float32 range");
    }

    const std::uint32_t source = lower.payload_index;
    const std::uint32_t destination = upper.payload_index;
    if (source == destination) {
      return;
    }
    sources_.push_back(source);
    destinations_.push_back(destination);
    weights_.push_back(static_cast<float>(weight));
    axes_.push_back(static_cast<std::uint8_t>(axis));
  }

  const Octree& octree_;
  const std::vector<Descriptor>& nodes_;
  std::uint64_t grid_resolution_ = 1;
  std::vector<std::uint32_t> sources_;
  std::vector<std::uint32_t> destinations_;
  std::vector<float> weights_;
  std::vector<std::uint8_t> axes_;
};

void validate_options(const VoxelLossOptions& options) {
  if (!std::isfinite(options.huber_delta) || options.huber_delta <= 0.0f) {
    throw ValidationError("huber_delta must be finite and positive");
  }
  for (float axis_weight : options.axis_weights) {
    if (!std::isfinite(axis_weight) || axis_weight < 0.0f) {
      throw ValidationError("axis weights must be finite and non-negative");
    }
  }
}

std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ull;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
  return value ^ (value >> 31);
}

std::pair<std::uint64_t, std::uint64_t> permutation_parameters(
    std::size_t edge_count,
    std::uint64_t seed) {
  if (edge_count <= 1) {
    return {0, 1};
  }
  const std::uint64_t count = static_cast<std::uint64_t>(edge_count);
  const std::uint64_t start = splitmix64(seed) % count;
  std::uint64_t stride = (splitmix64(seed ^ 0xd1b54a32d192ed03ull) % count) | 1ull;
  while (std::gcd(stride, count) != 1ull) {
    stride += 2ull;
    if (stride >= count) {
      stride %= count;
      if (stride == 0) {
        stride = 1;
      }
    }
  }
  return {start, stride};
}

template <typename T>
T penalty_value(T difference, VoxelPenalty penalty, T huber_delta) {
  const T absolute = std::abs(difference);
  switch (penalty) {
    case VoxelPenalty::L1:
      return absolute;
    case VoxelPenalty::L2:
      return difference * difference;
    case VoxelPenalty::Huber:
      return absolute <= huber_delta
          ? T{0.5} * difference * difference
          : huber_delta * (absolute - T{0.5} * huber_delta);
  }
  return T{0};
}

template <typename T>
T voxel_neighbor_loss(
    const VoxelAdjacency& adjacency,
    const T* values,
    std::size_t payload_rows,
    std::size_t channels,
    const T* importance,
    const VoxelLossOptions& options) {
  adjacency.validate();
  validate_options(options);
  if (channels == 0) {
    throw ValidationError("voxel values must have at least one channel");
  }
  if (payload_rows < adjacency.minimum_payload_rows()) {
    throw ValidationError("voxel values do not contain every adjacency payload row");
  }
  if (payload_rows != 0 && values == nullptr) {
    throw ValidationError("voxel values pointer cannot be null");
  }

  const std::size_t edge_count = adjacency.num_edges();
  const std::size_t selected_count =
      options.sample_count == 0 ? edge_count : std::min(options.sample_count, edge_count);
  if (selected_count == 0) {
    return T{0};
  }
  const auto [start, stride] =
      selected_count == edge_count ? std::pair<std::uint64_t, std::uint64_t>{0, 1}
                                   : permutation_parameters(edge_count, options.seed);

  T numerator = T{0};
  T denominator = T{0};
  for (std::size_t selected_index = 0; selected_index < selected_count; ++selected_index) {
    const std::size_t edge_index = static_cast<std::size_t>(
        (start + static_cast<std::uint64_t>(selected_index) * stride) %
        static_cast<std::uint64_t>(edge_count));
    const std::uint32_t source = adjacency.sources()[edge_index];
    const std::uint32_t destination = adjacency.destinations()[edge_index];
    const std::uint8_t axis = adjacency.axes()[edge_index];
    const T geometric_weight =
        static_cast<T>(adjacency.weights()[edge_index]) * static_cast<T>(options.axis_weights[axis]);
    if (geometric_weight == T{0}) {
      continue;
    }
    T pair_importance = T{1};
    if (importance != nullptr) {
      pair_importance = T{0.5} * (importance[source] + importance[destination]);
      if (!std::isfinite(pair_importance) || pair_importance < T{0}) {
        throw ValidationError("importance values must be finite and non-negative");
      }
    }
    T edge_loss = T{0};
    for (std::size_t channel = 0; channel < channels; ++channel) {
      const T difference =
          values[static_cast<std::size_t>(source) * channels + channel] -
          values[static_cast<std::size_t>(destination) * channels + channel];
      edge_loss += penalty_value(difference, options.penalty, static_cast<T>(options.huber_delta));
    }
    edge_loss /= static_cast<T>(channels);
    numerator += geometric_weight * pair_importance * edge_loss;
    denominator += geometric_weight;
  }

  if (options.reduction == VoxelReduction::Sum) {
    return numerator;
  }
  return denominator > T{0} ? numerator / denominator : T{0};
}

}  // namespace

VoxelAdjacency::VoxelAdjacency(
    std::size_t num_leaves,
    std::uint64_t topology_signature,
    std::vector<std::uint32_t> sources,
    std::vector<std::uint32_t> destinations,
    std::vector<float> weights,
    std::vector<std::uint8_t> axes)
    : num_leaves_(num_leaves),
      topology_signature_(topology_signature),
      sources_(std::move(sources)),
      destinations_(std::move(destinations)),
      weights_(std::move(weights)),
      axes_(std::move(axes)) {
  std::uint32_t maximum_payload_index = 0;
  bool has_payload = false;
  for (std::uint32_t source : sources_) {
    maximum_payload_index = std::max(maximum_payload_index, source);
    has_payload = true;
  }
  for (std::uint32_t destination : destinations_) {
    maximum_payload_index = std::max(maximum_payload_index, destination);
    has_payload = true;
  }
  minimum_payload_rows_ =
      has_payload ? static_cast<std::size_t>(maximum_payload_index) + 1u : 0u;
  validate();
}

std::size_t VoxelAdjacency::memory_bytes() const noexcept {
  return sources_.size() * sizeof(std::uint32_t) +
      destinations_.size() * sizeof(std::uint32_t) +
      weights_.size() * sizeof(float) +
      axes_.size() * sizeof(std::uint8_t);
}

void VoxelAdjacency::validate() const {
  if (sources_.size() != destinations_.size() ||
      sources_.size() != weights_.size() ||
      sources_.size() != axes_.size()) {
    throw ValidationError("voxel adjacency arrays must have matching sizes");
  }
  for (std::size_t index = 0; index < sources_.size(); ++index) {
    if (!std::isfinite(weights_[index]) || weights_[index] <= 0.0f) {
      throw ValidationError("voxel adjacency weights must be finite and positive");
    }
    if (axes_[index] > 2u) {
      throw ValidationError("voxel adjacency axes must be in the range [0, 2]");
    }
  }
}

VoxelAdjacency build_voxel_adjacency(const Octree& octree) {
  if (octree.max_depth() < 0 || octree.max_depth() >= std::numeric_limits<int>::digits) {
    throw ValidationError("voxel adjacency grid resolution exceeds the supported depth range");
  }
  switch (octree.branching()) {
    case BranchingMode::Octree8:
      if (octree.leaf_specs().size() != octree.leaf_payload_indices().size()) {
        throw ValidationError("voxel adjacency requires complete leaf_specs metadata");
      }
      return AdjacencyBuilder{octree, octree.nodes()}.build();
    case BranchingMode::Wide4:
      if (octree.max_depth() % 2 != 0) {
        throw ValidationError("wide4 trees require an even max_depth");
      }
      return AdjacencyBuilder{octree, octree.wide_nodes()}.build();
  }
  throw ValidationError("unsupported branching mode for voxel adjacency");
}

float voxel_neighbor_loss_float(
    const VoxelAdjacency& adjacency,
    const float* values,
    std::size_t payload_rows,
    std::size_t channels,
    const float* importance,
    const VoxelLossOptions& options) {
  return voxel_neighbor_loss(adjacency, values, payload_rows, channels, importance, options);
}

double voxel_neighbor_loss_double(
    const VoxelAdjacency& adjacency,
    const double* values,
    std::size_t payload_rows,
    std::size_t channels,
    const double* importance,
    const VoxelLossOptions& options) {
  return voxel_neighbor_loss(adjacency, values, payload_rows, channels, importance, options);
}

}  // namespace svo
