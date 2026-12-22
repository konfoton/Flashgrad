#include "cuda/memory.h"

#include <cuda_runtime.h>

#include "flashgrad/cuda/check.h"

namespace flashgrad::cuda::detail {

DeviceGuard::DeviceGuard(int device) {
  FG_CUDA_CHECK(cudaGetDevice(&previous_));
  if (device != previous_) FG_CUDA_CHECK(cudaSetDevice(device));
}

DeviceGuard::~DeviceGuard() { cudaSetDevice(previous_); }

Buffer allocate_pinned(std::size_t nbytes) {
  if (nbytes == 0) return Buffer(nullptr, [](void*) {});
  void* ptr = nullptr;
  FG_CUDA_CHECK(cudaHostAlloc(&ptr, nbytes, cudaHostAllocDefault));
  return Buffer(ptr, [](void* p) { cudaFreeHost(p); });
}

void copy_host_to_device_async(void* dst, int dst_device, const void* src, std::size_t nbytes,
                               StreamHandle stream) {
  if (nbytes == 0) return;
  DeviceGuard guard(dst_device);
  FG_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
}

void copy_host_to_device(void* dst, int dst_device, const void* src, std::size_t nbytes) {
  if (nbytes == 0) return;
  const StreamHandle stream = current_stream(dst_device).handle();
  copy_host_to_device_async(dst, dst_device, src, nbytes, stream);
  FG_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void copy_device_to_host(void* dst, const void* src, int src_device, std::size_t nbytes) {
  if (nbytes == 0) return;
  DeviceGuard guard(src_device);
  const StreamHandle stream = current_stream(src_device).handle();
  FG_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, stream));
  FG_CUDA_CHECK(cudaStreamSynchronize(stream));  // `dst` may be pinned memory
}

void copy_device_to_device(void* dst, int dst_device, const void* src, int src_device,
                           std::size_t nbytes) {
  if (nbytes == 0) return;
  const Stream dst_stream = current_stream(dst_device);
  if (dst_device == src_device) {
    DeviceGuard guard(dst_device);
    FG_CUDA_CHECK(
        cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, dst_stream.handle()));
    return;
  }
  const Stream src_stream = current_stream(src_device);
  dst_stream.wait(src_stream);  // `src` is complete
  {
    DeviceGuard guard(dst_device);
    FG_CUDA_CHECK(
        cudaMemcpyPeerAsync(dst, dst_device, src, src_device, nbytes, dst_stream.handle()));
  }
  src_stream.wait(dst_stream);  // `src` isn't reused before the copy has read it
}

}  // namespace flashgrad::cuda::detail
