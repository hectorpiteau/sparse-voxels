#pragma once

#include <cstdint>

#include <glm/ext/vector_int3.hpp>

#include <svo/Error.hpp>

namespace svo {

inline constexpr int kMortonBitsPerAxis = 21;

/// Interleave coordinate bits in Octree8 child-slot order (x, y, z from low to high).
/// Each coordinate must be in [0, 2^21).
constexpr std::uint64_t morton_encode_3d(const glm::ivec3& coordinate) {
  constexpr int kCoordinateLimit = 1 << kMortonBitsPerAxis;
  const int axis_bits = coordinate.x | coordinate.y | coordinate.z;
  if (axis_bits < 0 || axis_bits >= kCoordinateLimit) {
    throw ValidationError("Morton coordinates must be in [0, 2^21)");
  }

  std::uint64_t code = 0;
  for (int bit = 0; (axis_bits >> bit) != 0; ++bit) {
    const auto x = static_cast<std::uint64_t>((coordinate.x >> bit) & 1);
    const auto y = static_cast<std::uint64_t>((coordinate.y >> bit) & 1);
    const auto z = static_cast<std::uint64_t>((coordinate.z >> bit) & 1);
    code |= (x | (y << 1) | (z << 2)) << (3 * bit);
  }
  return code;
}

/// Recover the coordinates from a 63-bit Morton code.
/// This function is constexpr when GLM's vector constructors are constexpr.
inline GLM_CONSTEXPR glm::ivec3 morton_decode_3d(std::uint64_t code) {
  if ((code >> (3 * kMortonBitsPerAxis)) != 0) {
    throw ValidationError("3D Morton codes must be in [0, 2^63)");
  }

  glm::ivec3 coordinate{0};
  for (int bit = 0; code != 0; ++bit, code >>= 3) {
    coordinate.x |= static_cast<int>(code & 1) << bit;
    coordinate.y |= static_cast<int>((code >> 1) & 1) << bit;
    coordinate.z |= static_cast<int>((code >> 2) & 1) << bit;
  }
  return coordinate;
}

}  // namespace svo
