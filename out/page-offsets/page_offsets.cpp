#include "page_offsets.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <svo/Error.hpp>

namespace svo::experiment {
namespace {

template <typename Descriptor>
AbsoluteDescriptor absolute(Descriptor descriptor) noexcept {
  if constexpr (std::is_same_v<Descriptor, NodeDescriptor>) {
    return AbsoluteDescriptor::from_packed(descriptor);
  } else {
    return descriptor;
  }
}

bool span_fits(std::uint32_t base, std::uint8_t mask, std::size_t count) noexcept {
  return base <= count && static_cast<std::size_t>(std::popcount(mask)) <= count - base;
}

}  // namespace

PageLocalDescriptors PageLocalDescriptors::encode(std::span<const NodeDescriptor> nodes, std::size_t leaf_count) {
  return encode_impl(nodes, leaf_count);
}

PageLocalDescriptors PageLocalDescriptors::encode(std::span<const AbsoluteDescriptor> nodes, std::size_t leaf_count) {
  return encode_impl(nodes, leaf_count);
}

template <typename Descriptor>
PageLocalDescriptors PageLocalDescriptors::encode_impl(std::span<const Descriptor> nodes, std::size_t leaf_count) {
  constexpr auto max_index = std::numeric_limits<std::uint32_t>::max();
  constexpr auto max_count = static_cast<std::uint64_t>(max_index) + 1;
  if (nodes.size() > max_count || leaf_count > max_count) {
    throw ValidationError("page-local node and leaf counts exceed 32-bit index capacity");
  }
  if (nodes.empty() && leaf_count != 0) {
    throw ValidationError("empty descriptor array cannot reference leaves");
  }

  PageLocalDescriptors encoded;
  encoded.records_.resize(nodes.size());
  const auto page_count = nodes.size() / kNodesPerPage + (nodes.size() % kNodesPerPage != 0);
  encoded.pages_.resize(page_count);
  std::vector<std::uint32_t> overflow;

  for (std::size_t page_index = 0; page_index < page_count; ++page_index) {
    const auto first = page_index * kNodesPerPage;
    const auto count = std::min(kNodesPerPage, nodes.size() - first);
    Page page{0, 0, static_cast<std::uint32_t>(overflow.size())};
    bool child_anchor_found = false;
    bool payload_anchor_found = false;
    for (std::size_t i = first; i < first + count && !(child_anchor_found && payload_anchor_found); ++i) {
      const auto descriptor = absolute(nodes[i]);
      if (!child_anchor_found && (descriptor.child_mask & ~descriptor.leaf_mask) != 0) {
        page.child_anchor = descriptor.child_base;
        child_anchor_found = true;
      }
      if (!payload_anchor_found && descriptor.leaf_mask != 0) {
        page.payload_anchor = descriptor.payload_base;
        payload_anchor_found = true;
      }
    }
    encoded.pages_[page_index] = page;

    const auto encode_base = [&](std::uint32_t value, std::uint32_t anchor) -> std::uint16_t {
      if (value >= anchor && value - anchor < kEscapeBit) {
        return static_cast<std::uint16_t>(value - anchor);
      }
      if (value == 0) {
        return kZero;
      }
      const auto offset = overflow.size() - page.escape_start;
      overflow.push_back(value);
      return static_cast<std::uint16_t>(kEscapeBit | offset);
    };

    for (std::size_t i = first; i < first + count; ++i) {
      const auto descriptor = absolute(nodes[i]);
      const auto child_mask = descriptor.child_mask;
      const auto leaf_mask = descriptor.leaf_mask;
      if ((leaf_mask & child_mask) != leaf_mask) {
        throw ValidationError("page-local leaf mask must be a subset of child mask");
      }
      if (!span_fits(descriptor.child_base, static_cast<std::uint8_t>(child_mask & ~leaf_mask), nodes.size()) ||
          !span_fits(descriptor.payload_base, leaf_mask, leaf_count)) {
        throw ValidationError("page-local descriptor span exceeds its buffer");
      }

      const auto child_token = encode_base(descriptor.child_base, page.child_anchor);
      const auto payload_token = encode_base(descriptor.payload_base, page.payload_anchor);
      encoded.records_[i] = {child_mask, leaf_mask, child_token, payload_token};
      encoded.child_escapes_ += child_token >= kEscapeBit && child_token != kZero;
    }
    if (overflow.size() > max_index) {
      throw ValidationError("page-local escape table exceeds 32-bit capacity");
    }
  }

  // Release the staging vector's growth slack from the retained representation.
  encoded.overflow_ = std::vector<std::uint32_t>(overflow.begin(), overflow.end());
  return encoded;
}

DescriptorStorage PageLocalDescriptors::storage() const noexcept {
  return {records_.capacity() * sizeof(Record), pages_.capacity() * sizeof(Page),
          overflow_.capacity() * sizeof(std::uint32_t)};
}

AbsoluteDescriptor PageLocalDescriptors::at(std::size_t index) const {
  if (index >= size()) {
    throw std::out_of_range("page-local descriptor index out of range");
  }
  return (*this)[index];
}

std::vector<NodeDescriptor> PageLocalDescriptors::to_packed() const {
  std::vector<NodeDescriptor> nodes(size());
  for (std::size_t i = 0; i < size(); ++i) {
    const auto descriptor = (*this)[i];
    if (descriptor.child_base > NodeDescriptor::kChildBaseMask ||
        descriptor.payload_base > NodeDescriptor::kPayloadBaseMask) {
      throw ValidationError("page-local base exceeds the packed descriptor's 24-bit capacity");
    }
    nodes[i] = NodeDescriptor::pack(descriptor.child_mask, descriptor.leaf_mask,
                                    descriptor.child_base, descriptor.payload_base);
  }
  return nodes;
}

}  // namespace svo::experiment
