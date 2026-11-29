#include "flashgrad/cuda/stream.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "cuda/memory.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/check.h"
#include "flashgrad/cuda/runtime.h"

namespace flashgrad::cuda {

namespace {

int resolve_device(int device, const char* op) {
  if (device == -1) return current_device();
  const int count = device_count();
  FG_CHECK(device >= 0 && device < count, op, ": invalid CUDA device cuda:", device, " (", count,
           " device(s) available)");
  return device;
}

// The streams of one device's pool, created together on first use and never destroyed (they
// may be in use until the program exits, and the runtime may be shut down before static
// destructors run).
struct DeviceStreams {
  std::once_flag created;
  std::array<StreamHandle, Stream::kPoolSize> streams{};
  std::atomic<unsigned> next{0};
};

std::vector<std::unique_ptr<DeviceStreams>>& stream_pools() {
  static auto* pools = [] {
    auto* p = new std::vector<std::unique_ptr<DeviceStreams>>();
    const int count = device_count();
    for (int d = 0; d < count; ++d) p->push_back(std::make_unique<DeviceStreams>());
    return p;
  }();
  return *pools;
}

// The calling thread's current stream per device; empty until set_current_stream.
std::vector<StreamHandle>& thread_current_streams() {
  thread_local std::vector<StreamHandle> current;
  return current;
}

}  // namespace

// Stream

Stream Stream::default_stream(int device) {
  return Stream(nullptr, resolve_device(device, "Stream::default_stream"));
}

Stream Stream::from_pool(int device) {
  device = resolve_device(device, "Stream::from_pool");
  DeviceStreams& pool = *stream_pools()[static_cast<std::size_t>(device)];
  std::call_once(pool.created, [&] {
    detail::DeviceGuard guard(device);
    for (StreamHandle& s : pool.streams) {
      FG_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
  });
  const unsigned i = pool.next.fetch_add(1, std::memory_order_relaxed) % kPoolSize;
  return Stream(pool.streams[i], device);
}

Stream Stream::wrap(StreamHandle handle, int device) {
  FG_CHECK(handle != cudaStreamLegacy && handle != cudaStreamPerThread,
           "Stream::wrap: cudaStreamLegacy and cudaStreamPerThread aren't supported; use "
           "Stream::default_stream or a stream from cudaStreamCreate");
  return Stream(handle, resolve_device(device, "Stream::wrap"));
}

bool Stream::query() const {
  detail::DeviceGuard guard(device_);
  const cudaError_t err = cudaStreamQuery(handle_);
  if (err == cudaErrorNotReady) {
    (void)cudaGetLastError();  // not a real error, don't leave it for later checks
    return false;
  }
  FG_CUDA_CHECK(err);
  return true;
}

void Stream::synchronize() const {
  detail::DeviceGuard guard(device_);
  FG_CUDA_CHECK(cudaStreamSynchronize(handle_));
}

void Stream::wait(const Event& event) const {
  if (!event.recorded()) return;
  detail::DeviceGuard guard(device_);
  FG_CUDA_CHECK(cudaStreamWaitEvent(handle_, event.handle(), 0));
}

void Stream::wait(const Stream& other) const {
  if (other == *this) return;
  Event event;
  event.record(other);
  wait(event);
}  // destroying a recorded event is fine: the wait was already enqueued

// Current stream 

Stream current_stream(int device) {
  device = resolve_device(device, "current_stream");
  const std::vector<StreamHandle>& current = thread_current_streams();
  const auto d = static_cast<std::size_t>(device);
  return Stream(d < current.size() ? current[d] : nullptr, device);
}

void set_current_stream(const Stream& stream) {
  std::vector<StreamHandle>& current = thread_current_streams();
  const auto d = static_cast<std::size_t>(stream.device());
  if (d >= current.size()) current.resize(d + 1, nullptr);
  current[d] = stream.handle();
}

StreamGuard::StreamGuard(const Stream& stream)
    : previous_stream_(current_stream(stream.device())), previous_device_(current_device()) {
  if (stream.device() != previous_device_) set_device(stream.device());
  set_current_stream(stream);
}

StreamGuard::~StreamGuard() {
  set_current_stream(previous_stream_);
  cudaSetDevice(previous_device_);
}

// Event

Event::~Event() {
  if (handle_ != nullptr) cudaEventDestroy(handle_);
}

Event::Event(Event&& other) noexcept
    : enable_timing_(other.enable_timing_),
      handle_(std::exchange(other.handle_, nullptr)),
      device_(std::exchange(other.device_, -1)) {}

Event& Event::operator=(Event&& other) noexcept {
  if (this != &other) {
    if (handle_ != nullptr) cudaEventDestroy(handle_);
    enable_timing_ = other.enable_timing_;
    handle_ = std::exchange(other.handle_, nullptr);
    device_ = std::exchange(other.device_, -1);
  }
  return *this;
}

void Event::record(const Stream& stream) {
  detail::DeviceGuard guard(stream.device());
  if (handle_ == nullptr) {
    const unsigned flags = enable_timing_ ? cudaEventDefault : cudaEventDisableTiming;
    FG_CUDA_CHECK(cudaEventCreateWithFlags(&handle_, flags));
    device_ = stream.device();
  }
  FG_CHECK(stream.device() == device_, "Event::record: the event belongs to cuda:", device_,
           ", got a stream on cuda:", stream.device());
  FG_CUDA_CHECK(cudaEventRecord(handle_, stream.handle()));
}

bool Event::query() const {
  if (handle_ == nullptr) return true;
  const cudaError_t err = cudaEventQuery(handle_);
  if (err == cudaErrorNotReady) {
    (void)cudaGetLastError();
    return false;
  }
  FG_CUDA_CHECK(err);
  return true;
}

void Event::synchronize() const {
  if (handle_ != nullptr) FG_CUDA_CHECK(cudaEventSynchronize(handle_));
}

float Event::elapsed_ms(const Event& end) const {
  FG_CHECK(enable_timing_ && end.enable_timing_,
           "Event::elapsed_ms: both events need enable_timing");
  FG_CHECK(recorded() && end.recorded(), "Event::elapsed_ms: both events must be recorded");
  FG_CUDA_CHECK(cudaEventSynchronize(end.handle_));  // both have completed by then
  float ms = 0.0f;
  FG_CUDA_CHECK(cudaEventElapsedTime(&ms, handle_, end.handle_));
  return ms;
}

// Record stream

void record_stream(const Tensor& t, const Stream& stream) {
  FG_CHECK(t.defined(), "record_stream: undefined tensor");
  if (!t.device().is_cuda() || t.storage().data() == nullptr) return;
  FG_CHECK(t.device().index() == stream.device(), "record_stream: ", describe(t),
           " is on another device than the stream (cuda:", stream.device(), ")");
  detail::record_stream(t.storage().data(), stream.handle());
}

}  // namespace flashgrad::cuda
