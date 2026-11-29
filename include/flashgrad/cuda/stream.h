#pragma once

#include <cstddef>

// The same types as cudaStream_t and cudaEvent_t, declared here so code that uses streams
// doesn't depend on cuda_runtime.h.
struct CUstream_st;
struct CUevent_st;

namespace flashgrad {
class Tensor;
}  // namespace flashgrad

// CUDA streams and events.
//
// Every CUDA op runs on the *current stream* of its tensors' device. Each thread has its own
// current stream per device, initially the device's default (legacy) stream; StreamGuard
// changes it for a scope:
//
//   const cuda::Stream side = cuda::Stream::from_pool();
//   {
//     const cuda::StreamGuard guard(side);
//     y = matmul(x, w);           // runs on `side`
//   }
//   cuda::current_stream().wait(side);  // later work on the default stream sees y
//
// Work on different streams is not ordered: use Stream::wait (or Event) before reading on one
// stream what another stream wrote. Memory is cached per stream (flashgrad/cuda/allocator.h),
// so a tensor used on a stream other than the one it was allocated on must be passed to
// record_stream, or its memory may be reused while that stream still reads it.
//
// Autograd's backward runs every op on the current stream when backward() is called.
namespace flashgrad::cuda {

using StreamHandle = CUstream_st*;  // == cudaStream_t; nullptr is the default stream
using EventHandle = CUevent_st*;    // == cudaEvent_t

class Event;

// A non-owning handle to a CUDA stream on one device; cheap to copy. Streams handed out by
// from_pool are never destroyed, so a Stream never dangles.
class Stream {
 public:
  // The default (legacy) stream of `device`; -1 is the current device.
  static Stream default_stream(int device = -1);
  // A stream from a per-device pool of kPoolSize non-blocking streams, handed out round-robin
  // (so different calls may return the same stream). Non-blocking: it doesn't synchronize
  // implicitly with the default stream.
  static Stream from_pool(int device = -1);
  static constexpr int kPoolSize = 32;

  // Wraps an existing stream, e.g. one created with cudaStreamCreate (not cudaStreamLegacy or
  // cudaStreamPerThread). Memory allocated on it stays cached under its handle, and a new
  // stream may get the same handle once it's destroyed, so before destroying it: free the
  // tensors recorded on it (record_stream) and synchronize it.
  static Stream wrap(StreamHandle handle, int device);

  StreamHandle handle() const noexcept { return handle_; }
  int device() const noexcept { return device_; }
  bool is_default() const noexcept { return handle_ == nullptr; }

  // True when all work queued on the stream has finished.
  bool query() const;
  // Blocks the host until all work queued on the stream has finished.
  void synchronize() const;
  // Work queued on this stream from now on waits for `event` (no-op if it was never recorded).
  void wait(const Event& event) const;
  // Work queued on this stream from now on waits for all work queued on `other` so far.
  void wait(const Stream& other) const;

  friend bool operator==(const Stream&, const Stream&) = default;

 private:
  Stream(StreamHandle handle, int device) : handle_(handle), device_(device) {}
  friend Stream current_stream(int device);

  StreamHandle handle_ = nullptr;
  int device_ = 0;
};

// The calling thread's current stream on `device`; -1 is the current device.
Stream current_stream(int device = -1);
// Makes `stream` the calling thread's current stream on its device (doesn't change the
// current device).
void set_current_stream(const Stream& stream);

// Makes `stream` the current stream of its device and its device the current device for the
// lifetime of the guard; restores both afterwards.
class StreamGuard {
 public:
  explicit StreamGuard(const Stream& stream);
  ~StreamGuard();
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;

 private:
  Stream previous_stream_;
  int previous_device_;
};

// A CUDA event: marks a point in a stream's work. The underlying event is created on the
// recorded stream's device at the first record(); an event can only be recorded on streams of
// that device.
class Event {
 public:
  // With timing enabled, elapsed_ms can be used (slightly slower to record).
  explicit Event(bool enable_timing = false) : enable_timing_(enable_timing) {}
  ~Event();
  Event(Event&& other) noexcept;
  Event& operator=(Event&& other) noexcept;
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  // Captures the work queued on `stream` so far (by default the current stream).
  void record(const Stream& stream);
  void record() { record(current_stream()); }
  bool recorded() const noexcept { return handle_ != nullptr; }
  // True when the captured work has finished (or the event was never recorded).
  bool query() const;
  // Blocks the host until the captured work has finished.
  void synchronize() const;
  // Milliseconds between this event and `end`, recorded later on the same stream; both need
  // timing. Blocks until `end` has completed.
  float elapsed_ms(const Event& end) const;

  EventHandle handle() const noexcept { return handle_; }
  int device() const noexcept { return device_; }

 private:
  bool enable_timing_;
  EventHandle handle_ = nullptr;
  int device_ = -1;
};

// Marks the memory of the CUDA tensor `t` as used on `stream`: when it's freed, the caching
// allocator waits for the work queued on `stream` by then before handing it out again. Needed
// whenever a tensor is used on a stream other than the one it was allocated on. No-op for CPU
// tensors, tensors without elements and the allocation stream itself.
void record_stream(const Tensor& t, const Stream& stream);

}  // namespace flashgrad::cuda
