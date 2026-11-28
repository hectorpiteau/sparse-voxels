#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <svo/Octree.hpp>

namespace svo::experiment {

// Absolute Octree8 fields for testing addresses beyond the public 24-bit bases.
struct AbsoluteDescriptor {
  std::uint8_t child_mask;
  std::uint8_t leaf_mask;
  std::uint32_t child_base;
  std::uint32_t payload_base;

  static constexpr AbsoluteDescriptor from_packed(NodeDescriptor descriptor) noexcept {
    return {descriptor.child_mask(), descriptor.leaf_mask(), descriptor.child_base(), descriptor.payload_base()};
  }

  bool operator==(const AbsoluteDescriptor&) const = default;
};

struct DescriptorStorage {
  std::size_t records;
  std::size_t pages;
  std::size_t escapes;
};

class PageLocalDescriptors {
 public:
  static constexpr std::size_t kNodesPerPage = 256;

  // Validates masks and spans against the supplied counts. Node order, leaf IDs
  // and both base fields (including inactive fields) are preserved.
  static PageLocalDescriptors encode(std::span<const NodeDescriptor> nodes, std::size_t leaf_count);
  static PageLocalDescriptors encode(std::span<const AbsoluteDescriptor> nodes, std::size_t leaf_count);

  std::size_t size() const noexcept { return records_.size(); }
  std::size_t child_escapes() const noexcept { return child_escapes_; }
  std::size_t payload_escapes() const noexcept { return overflow_.size() - child_escapes_; }
  DescriptorStorage storage() const noexcept;

  // The caller must supply a valid node index when using unchecked access.
  AbsoluteDescriptor operator[](std::size_t index) const noexcept {
    const auto& page = pages_[index / kNodesPerPage];
    const auto& record = records_[index];
    return {record.child_mask, record.leaf_mask,
            decode_base(record.child_token, page.child_anchor, page.escape_start),
            decode_base(record.payload_token, page.payload_anchor, page.escape_start)};
  }

  AbsoluteDescriptor at(std::size_t index) const;
  std::vector<NodeDescriptor> to_packed() const;

 private:
  struct Record {
    std::uint8_t child_mask;
    std::uint8_t leaf_mask;
    std::uint16_t child_token;
    std::uint16_t payload_token;
  };

  struct Page {
    std::uint32_t child_anchor;
    std::uint32_t payload_anchor;
    std::uint32_t escape_start;
  };

  static_assert(sizeof(Record) == 6);
  static_assert(sizeof(Page) == 12);

  static constexpr std::uint16_t kEscapeBit = 0x8000;
  static constexpr std::uint16_t kZero = 0xffff;
  static_assert(2 * kNodesPerPage < kEscapeBit - 1);

  template <typename Descriptor>
  static PageLocalDescriptors encode_impl(std::span<const Descriptor> nodes, std::size_t leaf_count);

  std::uint32_t decode_base(std::uint16_t token, std::uint32_t anchor, std::uint32_t start) const noexcept {
    if (token < kEscapeBit) {
      return anchor + token;
    }
    if (token == kZero) {
      return 0;
    }
    return overflow_[static_cast<std::size_t>(start) + (token & (kEscapeBit - 1))];
  }

  std::vector<Record> records_;
  std::vector<Page> pages_;
  std::vector<std::uint32_t> overflow_;
  std::size_t child_escapes_ = 0;
};

}  // namespace svo::experiment
