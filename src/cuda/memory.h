#pragma once

#include <cstddef>

#include "flashgrad/core/allocator.h"
#include "flashgrad/cuda/stream.h"

// Raw CUDA memory management used by Storage and Tensor::copy_, and the device guard used
// by the kernel launchers. Kept free of CUDA headers so core code doesn't depend on
// cuda_runtime.h.
namespace flashgrad::cuda::detail {

// Makes `device` current for the lifetime of the guard.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device);
  ~DeviceGuard();
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

// Memory on `device` from the caching allocator (caching_allocator.cpp), cached under the
// calling thread's current stream of `device`; the Buffer returns it to the cache.
Buffer allocate(std::size_t nbytes, int device);

// Marks the block starting at `ptr` (from allocate) as used on `stream`; see
// cuda::record_stream.
void record_stream(void* ptr, StreamHandle stream);

// Copies ordered on the current stream of the device(s) involved. The host <-> device copies
// wait for the copy: the host buffer may be reused, and the device data read on any stream,
// as soon as they return.
void copy_host_to_device(void* dst, int dst_device, const void* src, std::size_t nbytes);
void copy_device_to_host(void* dst, const void* src, int src_device, std::size_t nbytes);
// Between devices, the copy runs on the destination's current stream after the work queued on
// the source's current stream, which in turn waits for the copy before it can reuse `src`.
void copy_device_to_device(void* dst, int dst_device, const void* src, int src_device,
                           std::size_t nbytes);

}  // namespace flashgrad::cuda::detail
