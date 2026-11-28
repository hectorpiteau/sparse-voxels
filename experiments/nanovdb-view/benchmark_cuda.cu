#include <cstddef>
#include <cstdint>

namespace {

__global__ void sweep_cache(std::uint32_t* buffer, std::size_t count) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) buffer[index] += 1;
}

}  // namespace

void evict_gpu_cache(std::uint32_t* buffer, std::size_t count, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  sweep_cache<<<static_cast<unsigned>((count + threads - 1) / threads), threads, 0, stream>>>(buffer, count);
}
