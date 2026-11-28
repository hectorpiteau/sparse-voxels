#include "NanoVdbViewInternal.hpp"

#include <svo/DeviceBuffer.hpp>

namespace svo::experimental {
namespace {

struct DeviceLevel {
  const IndexGrid* grid;
  const LeafMapping* mapping;
  int shift;
};

__global__ void query_kernel(const DeviceLevel* levels, int level_count, PointTransform transform,
                             const glm::vec3* points, std::int32_t* results, std::size_t count,
                             bool return_payload_indices) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  LeafMapping hit{-1, -1};
  if (transform.contains(points[i])) {
    const auto coord = transform.coord(points[i]);
    for (int depth = 0; depth < level_count; ++depth) {
      const DeviceLevel level = levels[depth];
      const auto index = level.grid->tree().getValue(at_depth(coord, level.shift));
      if (index != 0) {
        hit = level.mapping[index];
        break;
      }
    }
  }
  results[i] = return_payload_indices ? hit.row : hit.leaf;
}

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) throw Error(std::string(operation) + ": " + cudaGetErrorString(status));
}

}  // namespace

struct NanoVdbCudaView::Impl {
  PointTransform transform;
  std::vector<DeviceBuffer<std::byte>> grids;
  std::vector<DeviceBuffer<LeafMapping>> mappings;
  DeviceBuffer<DeviceLevel> levels;
  std::size_t bytes = 0;
  int device = 0;
};

NanoVdbCudaView::NanoVdbCudaView() = default;
NanoVdbCudaView::~NanoVdbCudaView() = default;
NanoVdbCudaView::NanoVdbCudaView(NanoVdbCudaView&&) noexcept = default;
NanoVdbCudaView& NanoVdbCudaView::operator=(NanoVdbCudaView&&) noexcept = default;

NanoVdbCudaView NanoVdbView::upload_cuda() const {
  NanoVdbCudaView view;
  view.impl_ = std::make_unique<NanoVdbCudaView::Impl>();
  auto& target = *view.impl_;
  target.transform = impl_->transform;
  check_cuda(cudaGetDevice(&target.device), "cudaGetDevice");
  std::vector<DeviceLevel> levels;
  for (const auto& level : impl_->levels) {
    // cudaMalloc supplies the alignment required by the official NanoGrid layout.
    auto& grid = target.grids.emplace_back(level.handle.bufferSize(), Device::CUDA);
    grid.copy_from_host(static_cast<const std::byte*>(level.handle.data()), grid.size());
    auto& mapping = target.mappings.emplace_back(
        DeviceBuffer<LeafMapping>::from_host(level.mapping, Device::CUDA));
    levels.push_back({reinterpret_cast<const IndexGrid*>(grid.data()), mapping.data(), level.shift});
    target.bytes += grid.size() + mapping.size() * sizeof(LeafMapping);
  }
  target.levels = DeviceBuffer<DeviceLevel>::from_host(levels, Device::CUDA);
  target.bytes += levels.size() * sizeof(DeviceLevel);
  return view;
}

std::size_t NanoVdbCudaView::device_bytes() const noexcept {
  return impl_ ? impl_->bytes : 0;
}

void NanoVdbCudaView::query(const glm::vec3* points, std::int32_t* results, std::size_t count,
                           bool return_payload_indices, CudaStreamHandle stream) const {
  if (count == 0) return;
  if (!impl_ || !points || !results) throw ValidationError("invalid NanoVDB CUDA query buffers");
  int device = 0;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  if (device != impl_->device) throw ValidationError("NanoVDB view belongs to another CUDA device");
  constexpr unsigned threads = 256;
  const std::size_t blocks = 1 + (count - 1) / threads;
  if (blocks > 0x7fffffff) throw ValidationError("NanoVDB CUDA query batch is too large");
  query_kernel<<<static_cast<unsigned>(blocks), threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      impl_->levels.data(), static_cast<int>(impl_->levels.size()), impl_->transform,
      points, results, count, return_payload_indices);
  check_cuda(cudaGetLastError(), "NanoVDB query kernel launch");
}

}  // namespace svo::experimental
