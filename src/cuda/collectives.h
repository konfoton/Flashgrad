#pragma once

#include <cstdint>

#include "flashgrad/cuda/stream.h"

// Kernels and runtime helpers behind distributed::Communicator (src/distributed). Kept free of
// CUDA headers like cuda/memory.h.
//
// Unlike the launchers in cuda/ops.h, these take raw pointers to contiguous float32 device
// memory and queue their work on any `stream` of `device`, not only the current one; they
// allocate nothing. A source pointer may point into another GPU's memory once `device` has
// peer access to that GPU (enable_peer_access). A count of 0 queues nothing.
namespace flashgrad::cuda::detail {

// dst[i] += src[i] for i < n. `dst` and `src` don't overlap.
void ring_accumulate(float* dst, const float* src, std::int64_t n, int device, StreamHandle stream);

// out[i] = a[i] + b[i] for i < n. `out` overlaps neither input.
void ring_add(float* out, const float* a, const float* b, std::int64_t n, int device,
              StreamHandle stream);

// dst[i] = src[i] for i < n, by a kernel on `device`. `dst` and `src` don't overlap.
void ring_copy(float* dst, const float* src, std::int64_t n, int device, StreamHandle stream);

// Copies n floats from `src` on `src_device` to `dst` on `dst_device` with the copy engines
// (cudaMemcpyPeerAsync), queued on `stream`, a stream of `dst_device`. Works between any two
// GPUs: without peer access, the driver stages the data through host memory.
void copy_peer(float* dst, int dst_device, const float* src, int src_device, std::int64_t n,
               StreamHandle stream);

// Whether kernels on `device` can access the memory of `peer` (once enable_peer_access has
// been called). Always true for device == peer.
bool can_access_peer(int device, int peer);

// Maps all memory of `peer` into the address space of `device`, so kernels on `device` can
// read and write it through ordinary pointers. Idempotent; a no-op for device == peer. Stays
// enabled until the program exits. Requires can_access_peer(device, peer).
void enable_peer_access(int device, int peer);

}  // namespace flashgrad::cuda::detail
