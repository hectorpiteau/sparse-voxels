#include <svo/Builder.hpp>
#include <svo/Camera.hpp>
#include <svo/CoarseOccupancy.hpp>
#include <svo/DeviceBuffer.hpp>
#include <svo/Error.hpp>
#include <svo/Interpolation.hpp>
#include <svo/Math.hpp>
#include <svo/Morton.hpp>
#include <svo/Octree.hpp>
#include <svo/Query.hpp>
#include <svo/Raycast.hpp>
#include <svo/Renderer.hpp>
#include <svo/Serialization.hpp>
#include <svo/Version.hpp>
#include <svo/VoxelRegularization.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#if defined(_MSVC_LANG)
static_assert(_MSVC_LANG >= 202002L, "svo public headers must be compiled as C++20 or newer");
#else
static_assert(__cplusplus >= 202002L, "svo public headers must be compiled as C++20 or newer");
#endif

namespace {

constexpr int kReferenceBitsPerAxis = 21;

std::uint64_t reference_morton_encode(const glm::ivec3& coordinate) {
  std::uint64_t code = 0;
  for (int axis = 0; axis < 3; ++axis) {
    for (int bit = 0; bit < kReferenceBitsPerAxis; ++bit) {
      if ((coordinate[axis] & (1 << bit)) != 0) {
        code |= std::uint64_t{1} << (3 * bit + axis);
      }
    }
  }
  return code;
}

glm::ivec3 reference_morton_decode(std::uint64_t code) {
  glm::ivec3 coordinate{0};
  for (int code_bit = 0; code_bit < 3 * kReferenceBitsPerAxis; ++code_bit) {
    if ((code & (std::uint64_t{1} << code_bit)) != 0) {
      coordinate[code_bit % 3] |= 1 << (code_bit / 3);
    }
  }
  return coordinate;
}

bool morton_matches_reference(const glm::ivec3& coordinate, std::uint64_t code) {
  if (svo::morton_encode_3d(coordinate) == reference_morton_encode(coordinate) &&
      svo::morton_decode_3d(code) == reference_morton_decode(code)) {
    return true;
  }
  std::cerr << "Morton reference mismatch for coordinate (" << coordinate.x << ", " << coordinate.y << ", "
            << coordinate.z << ") or code " << code << '\n';
  return false;
}

bool morton_reference_properties_hold() {
  constexpr int kAxisMask = (1 << kReferenceBitsPerAxis) - 1;
  constexpr auto kCodeMask = (std::uint64_t{1} << (3 * kReferenceBitsPerAxis)) - 1;
  if (!morton_matches_reference(glm::ivec3{0}, 0) ||
      !morton_matches_reference(glm::ivec3{kAxisMask}, kCodeMask)) {
    return false;
  }

  for (int axis = 0; axis < 3; ++axis) {
    for (int bit = 0; bit < kReferenceBitsPerAxis; ++bit) {
      glm::ivec3 coordinate{0};
      coordinate[axis] = 1 << bit;
      const auto code = std::uint64_t{1} << (3 * bit + axis);
      if (!morton_matches_reference(coordinate, code) ||
          !morton_matches_reference(glm::ivec3{kAxisMask} - coordinate, kCodeMask ^ code)) {
        return false;
      }
    }
  }

  std::mt19937_64 random{0x874ca302u};
  for (int sample = 0; sample < 10000; ++sample) {
    const glm::ivec3 coordinate{
        static_cast<int>(random() & kAxisMask),
        static_cast<int>(random() & kAxisMask),
        static_cast<int>(random() & kAxisMask)};
    if (!morton_matches_reference(coordinate, random() & kCodeMask)) {
      return false;
    }
  }
  return true;
}

GLM_CONSTEXPR bool morton_codes_match_expected_values() {
  for (int slot = 0; slot < 8; ++slot) {
    const glm::ivec3 child{slot & 1, (slot >> 1) & 1, (slot >> 2) & 1};
    if (svo::morton_encode_3d(child) != static_cast<std::uint64_t>(slot) ||
        svo::morton_encode_3d(child * 2) != (static_cast<std::uint64_t>(slot) << 3)) {
      return false;
    }
  }
  const glm::ivec3 max_coordinate{(1 << 21) - 1};
  const glm::ivec3 sample{197, 1 << 20, 55};
  return svo::morton_encode_3d({1, 0, 0}) < svo::morton_encode_3d({0, 0, 1}) &&
         svo::morton_encode_3d({1, 1, 1}) < svo::morton_encode_3d({2, 0, 0}) &&
         svo::morton_encode_3d(max_coordinate) == (std::uint64_t{1} << 63) - 1 &&
         svo::morton_decode_3d(0) == glm::ivec3{0, 0, 0} &&
         svo::morton_decode_3d(std::uint64_t{1} << 62) == glm::ivec3{0, 0, 1 << 20} &&
         svo::morton_decode_3d(svo::morton_encode_3d(sample)) == sample;
}

#if GLM_HAS_CONSTEXPR
static_assert(morton_codes_match_expected_values());
#endif

}  // namespace

int main() {
  if (!morton_codes_match_expected_values() || !morton_reference_properties_hold()) {
    return 1;
  }

  for (int axis = 0; axis < 3; ++axis) {
    for (int invalid : {-1, std::numeric_limits<int>::min(), 1 << kReferenceBitsPerAxis,
                        std::numeric_limits<int>::max()}) {
      glm::ivec3 coordinate{0};
      coordinate[axis] = invalid;
      try {
        (void)svo::morton_encode_3d(coordinate);
        return 1;
      } catch (const svo::ValidationError&) {
      }
    }
  }

  for (auto code : {std::uint64_t{1} << 63, std::numeric_limits<std::uint64_t>::max()}) {
    try {
      (void)svo::morton_decode_3d(code);
      return 1;
    } catch (const svo::ValidationError&) {
    }
  }

  std::vector<glm::ivec3> coordinates{{0, 0, 0}};
  std::vector<glm::vec3> points{{0.25f, 0.25f, 0.25f}};

  svo::BuildOptions build_options;
  svo::QueryOptions query_options;
  svo::RaycastOptions raycast_options;
  svo::RenderOptions render_options;
  svo::CoarseOccupancyGrid coarse_grid(16, svo::default_root_bounds());
  svo::CameraIntrinsics intrinsics{3, 3, 3.0f, 3.0f, 1.5f, 1.5f};
  svo::Camera camera = svo::Camera::from_intrinsics(
      {0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, -1.0f},
      {0.0f, 1.0f, 0.0f},
      intrinsics,
      svo::CameraConvention::OpenGL);
  svo::RayBatch rays = svo::generate_rays_cpu(camera);
  svo::DeviceBuffer<int> buffer(1);
  svo::NodeDescriptor descriptor =
      svo::NodeDescriptor::pack(0b00000001u, 0b00000001u, 0u, 0u);
  svo::Octree octree{
      1, svo::Device::CPU, svo::default_root_bounds(), {descriptor}, {0u}};
  svo::RaycastBatch raycast_results = svo::raycast_cpu(octree, rays, raycast_options);
  std::vector<float> payload{1.0f};
  std::vector<float> interpolation_results =
      svo::sample_trilinear_float(octree, points, payload.data(), payload.size(), 1);

  octree.validate();

  (void)coordinates;
  (void)points;
  (void)build_options;
  (void)query_options;
  (void)raycast_options;
  (void)render_options;
  (void)coarse_grid;
  (void)intrinsics;
  (void)camera;
  (void)rays;
  (void)raycast_results;
  (void)payload;
  (void)interpolation_results;
  (void)buffer;
  (void)descriptor;
  (void)octree;

  return 0;
}
