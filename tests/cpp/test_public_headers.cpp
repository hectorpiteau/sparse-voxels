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
#include <vector>

#if defined(_MSVC_LANG)
static_assert(_MSVC_LANG >= 202002L, "svo public headers must be compiled as C++20 or newer");
#else
static_assert(__cplusplus >= 202002L, "svo public headers must be compiled as C++20 or newer");
#endif

constexpr bool morton_matches_octree_child_slots() {
  for (int slot = 0; slot < 8; ++slot) {
    const glm::ivec3 child{slot & 1, (slot >> 1) & 1, (slot >> 2) & 1};
    if (svo::morton_encode_3d(child) != static_cast<std::uint64_t>(slot) ||
        svo::morton_encode_3d(child * 2) != (static_cast<std::uint64_t>(slot) << 3)) {
      return false;
    }
  }
  return true;
}

static_assert(morton_matches_octree_child_slots());
static_assert(svo::morton_encode_3d({1, 0, 0}) < svo::morton_encode_3d({0, 0, 1}));
static_assert(svo::morton_encode_3d({1, 1, 1}) < svo::morton_encode_3d({2, 0, 0}));
static_assert(svo::morton_encode_3d({(1 << 21) - 1, (1 << 21) - 1, (1 << 21) - 1}) ==
              (std::uint64_t{1} << 63) - 1);
static_assert(svo::morton_decode_3d(0) == glm::ivec3{0, 0, 0});
static_assert(svo::morton_decode_3d(std::uint64_t{1} << 62) == glm::ivec3{0, 0, 1 << 20});
static_assert(svo::morton_decode_3d(svo::morton_encode_3d({197, 1 << 20, 55})) ==
              glm::ivec3{197, 1 << 20, 55});

int main() {
  for (const glm::ivec3 invalid : {glm::ivec3{-1, 0, 0}, glm::ivec3{0, 1 << 21, 0}}) {
    try {
      (void)svo::morton_encode_3d(invalid);
      return 1;
    } catch (const svo::ValidationError&) {
    }
  }

  try {
    (void)svo::morton_decode_3d(std::uint64_t{1} << 63);
    return 1;
  } catch (const svo::ValidationError&) {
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
