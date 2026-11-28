#pragma once

#include <memory>
#include <span>

#include <svo/Octree.hpp>

namespace svo::experimental {

struct NanoVdbStorage {
  std::size_t grids = 0;
  std::size_t active_voxels = 0;
  std::size_t grid_bytes = 0;
  std::size_t mapping_bytes = 0;
};

#if SVO_ENABLE_CUDA
class NanoVdbCudaView;
#endif

// Derived immutable view. Each occupied Octree depth has its own ValueOnIndex grid.
// Row values and leaf IDs are snapshots of the source topology and mapping.
class NanoVdbView {
 public:
  explicit NanoVdbView(const Octree& tree);
  ~NanoVdbView();

  NanoVdbStorage storage() const noexcept;
  std::vector<std::int32_t> query(
      std::span<const glm::vec3> points, bool return_payload_indices = false) const;

#if SVO_ENABLE_CUDA
  // Synchronous upload to the current CUDA device. The result owns its device storage.
  NanoVdbCudaView upload_cuda() const;
#endif

 private:
  struct Impl;
  std::unique_ptr<const Impl> impl_;
};

#if SVO_ENABLE_CUDA
class NanoVdbCudaView {
 public:
  NanoVdbCudaView();
  ~NanoVdbCudaView();
  NanoVdbCudaView(NanoVdbCudaView&&) noexcept;
  NanoVdbCudaView& operator=(NanoVdbCudaView&&) noexcept;

  std::size_t device_bytes() const noexcept;
  // Points and results are device pointers. Keep the view alive through stream completion.
  void query(const glm::vec3* points, std::int32_t* results, std::size_t count,
             bool return_payload_indices = false, CudaStreamHandle stream = nullptr) const;

 private:
  friend class NanoVdbView;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace svo::experimental
