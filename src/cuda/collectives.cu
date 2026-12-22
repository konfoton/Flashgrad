#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cuda/collectives.h"
#include "cuda/memory.h"
#include "flashgrad/cuda/check.h"

// Flat elementwise kernels for the ring collectives (src/distributed/communicator.cpp) and the
// peer-access helpers they need. Each ring step launches one of these per rank. With the
// direct transport, `src` points into the previous rank's buffer on another GPU, and every
// load of it becomes an NVLink/PCIe read; on a single GPU (simulated ranks) it's ordinary
// device memory.
namespace flashgrad::cuda::detail {

namespace {

constexpr int kThreads = 256;
// Grid-stride loops: enough blocks to fill an RTX 3090 (82 SMs) several times over, without
// launching one block per 256 elements of a large buffer.
constexpr std::int64_t kMaxGridSize = 1024;

unsigned grid_size(std::int64_t n) {
  return static_cast<unsigned>(std::min((n + kThreads - 1) / kThreads, kMaxGridSize));
}

__device__ __forceinline__ std::int64_t first_index() {
  return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ std::int64_t grid_stride() {
  return static_cast<std::int64_t>(gridDim.x) * blockDim.x;
}

__global__ void __launch_bounds__(kThreads)
    accumulate_kernel(float* __restrict__ dst, const float* __restrict__ src, std::int64_t n) {
  for (std::int64_t i = first_index(); i < n; i += grid_stride()) dst[i] += src[i];
}

__global__ void __launch_bounds__(kThreads)
    add_kernel(float* __restrict__ out, const float* __restrict__ a, const float* __restrict__ b,
               std::int64_t n) {
  for (std::int64_t i = first_index(); i < n; i += grid_stride()) out[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(kThreads)
    copy_kernel(float* __restrict__ dst, const float* __restrict__ src, std::int64_t n) {
  for (std::int64_t i = first_index(); i < n; i += grid_stride()) dst[i] = src[i];
}

}  // namespace

void ring_accumulate(float* dst, const float* src, std::int64_t n, int device,
                     StreamHandle stream) {
  if (n == 0) return;
  DeviceGuard guard(device);
  accumulate_kernel<<<grid_size(n), kThreads, 0, stream>>>(dst, src, n);
  FG_CUDA_KERNEL_CHECK();
}

void ring_add(float* out, const float* a, const float* b, std::int64_t n, int device,
              StreamHandle stream) {
  if (n == 0) return;
  DeviceGuard guard(device);
  add_kernel<<<grid_size(n), kThreads, 0, stream>>>(out, a, b, n);
  FG_CUDA_KERNEL_CHECK();
}

void ring_copy(float* dst, const float* src, std::int64_t n, int device, StreamHandle stream) {
  if (n == 0) return;
  DeviceGuard guard(device);
  copy_kernel<<<grid_size(n), kThreads, 0, stream>>>(dst, src, n);
  FG_CUDA_KERNEL_CHECK();
}

void copy_peer(float* dst, int dst_device, const float* src, int src_device, std::int64_t n,
               StreamHandle stream) {
  if (n == 0) return;
  const std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(float);
  DeviceGuard guard(dst_device);
  if (dst_device == src_device) {
    FG_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream));
  } else {
    FG_CUDA_CHECK(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, nbytes, stream));
  }
}

bool can_access_peer(int device, int peer) {
  if (device == peer) return true;
  int can_access = 0;
  FG_CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, device, peer));
  return can_access != 0;
}

void enable_peer_access(int device, int peer) {
  if (device == peer) return;
  DeviceGuard guard(device);
  const cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();  // enabled before (e.g. by another Communicator): not an error
    return;
  }
  FG_CUDA_CHECK(err);
}

}  // namespace flashgrad::cuda::detail
