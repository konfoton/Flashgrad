#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "flashgrad/core/device.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/storage.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/allocator.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/cuda/stream.h"
#include "flashgrad/cuda/timer.h"
#include "reference.h"

namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

// FLASHGRAD_SYNC_KERNELS synchronizes the device after every kernel, which stream capture
// forbids and which never returns while a Gate holds a stream back.
#ifdef FLASHGRAD_SYNC_KERNELS
#define SKIP_IF_SYNC_KERNELS() GTEST_SKIP() << "FLASHGRAD_SYNC_KERNELS synchronizes the device"
#else
#define SKIP_IF_SYNC_KERNELS() static_cast<void>(0)
#endif

#define SKIP_IF_NO_CACHING() \
  if (!flashgrad::cuda::caching_enabled()) GTEST_SKIP() << "FLASHGRAD_NO_CACHING is set"

namespace fg = flashgrad;
namespace fgc = flashgrad::cuda;
using fg::Tensor;

constexpr std::size_t kMiB = std::size_t{1} << 20;

// Holds back all later work on a stream until open() (or destruction): a host function
// queued on the stream blocks until then. Makes "not run yet" deterministic in tests.
class Gate {
 public:
  explicit Gate(const fgc::Stream& stream) : stream_(stream) {
    EXPECT_EQ(cudaLaunchHostFunc(stream.handle(), &Gate::wait, this), cudaSuccess);
  }
  ~Gate() {
    open();
    cudaStreamSynchronize(stream_.handle());  // the host function no longer uses `this`
  }
  Gate(const Gate&) = delete;
  Gate& operator=(const Gate&) = delete;

  void open() {
    const std::lock_guard<std::mutex> lock(mutex_);
    open_ = true;
    cv_.notify_all();
  }

 private:
  static void wait(void* self) {
    auto* gate = static_cast<Gate*>(self);
    std::unique_lock<std::mutex> lock(gate->mutex_);
    gate->cv_.wait(lock, [&] { return gate->open_; });
  }

  fgc::Stream stream_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
};

fg::Storage gpu_storage(std::size_t nbytes) { return fg::Storage(nbytes, fg::Device::cuda()); }

class Streams : public ::testing::Test {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }
};

TEST_F(Streams, CurrentStreamIsTheDefaultStreamInitially) {
  const fgc::Stream current = fgc::current_stream();
  EXPECT_TRUE(current.is_default());
  EXPECT_EQ(current, fgc::Stream::default_stream());
  EXPECT_EQ(current.device(), fgc::current_device());
}

TEST_F(Streams, PoolHandsOutStreamsRoundRobin) {
  std::set<fgc::StreamHandle> handles;
  const fgc::Stream first = fgc::Stream::from_pool();
  handles.insert(first.handle());
  for (int i = 1; i < fgc::Stream::kPoolSize; ++i) {
    const fgc::Stream s = fgc::Stream::from_pool(0);
    EXPECT_FALSE(s.is_default());
    EXPECT_EQ(s.device(), 0);
    handles.insert(s.handle());
  }
  EXPECT_EQ(handles.size(), static_cast<std::size_t>(fgc::Stream::kPoolSize));
  EXPECT_EQ(fgc::Stream::from_pool(), first);  // wrapped around
  unsigned flags = 0;
  ASSERT_EQ(cudaStreamGetFlags(first.handle(), &flags), cudaSuccess);
  EXPECT_EQ(flags, static_cast<unsigned>(cudaStreamNonBlocking));
}

TEST_F(Streams, RejectsInvalidDevices) {
  EXPECT_THROW(fgc::Stream::from_pool(fgc::device_count()), fg::Error);
  EXPECT_THROW(fgc::Stream::default_stream(-2), fg::Error);
  EXPECT_THROW(fgc::current_stream(fgc::device_count()), fg::Error);
}

TEST_F(Streams, WrapRejectsPerThreadAndLegacyHandles) {
  // They name a different stream on each thread, which would break the per-stream cache.
  EXPECT_THROW(fgc::Stream::wrap(cudaStreamPerThread, 0), fg::Error);
  EXPECT_THROW(fgc::Stream::wrap(cudaStreamLegacy, 0), fg::Error);
}

TEST_F(Streams, HostDataIsReadyOnEveryStream) {
  // Copied on the default stream, read on a pool stream with no explicit wait: the copy has
  // completed when .cuda() returns. Large, so a copy still in flight would be caught.
  const std::int64_t n = std::int64_t{16} << 20;
  std::vector<float> values(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 1000);
  const Tensor x = fg::tensor(values, {n}).cuda();
  const fgc::Stream side = fgc::Stream::from_pool();
  fgc::record_stream(x, side);
  const fgc::StreamGuard guard(side);
  const Tensor y = x + 1.0f;
  const std::vector<float> got = y.to_vector();
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_EQ(got[i], static_cast<float>(i % 1000) + 1.0f) << i;
  }
}

TEST_F(Streams, GuardSetsAndRestoresTheCurrentStream) {
  const fgc::Stream a = fgc::Stream::from_pool();
  const fgc::Stream b = fgc::Stream::from_pool();
  {
    const fgc::StreamGuard outer(a);
    EXPECT_EQ(fgc::current_stream(), a);
    {
      const fgc::StreamGuard inner(b);
      EXPECT_EQ(fgc::current_stream(), b);
    }
    EXPECT_EQ(fgc::current_stream(), a);
  }
  EXPECT_TRUE(fgc::current_stream().is_default());
}

TEST_F(Streams, CurrentStreamIsPerThread) {
  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::StreamGuard guard(side);
  bool other_thread_default = false;
  std::thread([&] { other_thread_default = fgc::current_stream().is_default(); }).join();
  EXPECT_TRUE(other_thread_default);
  EXPECT_EQ(fgc::current_stream(), side);
}

// Stream capture records the work queued on the capturing stream into a graph instead of
// running it, so the op must have gone to the side stream. (Holding back a side stream with a
// Gate can't show this: streams may share hardware queues, so the default stream can wait too.)
TEST_F(Streams, OpsRunOnTheCurrentStream) {
  SKIP_IF_SYNC_KERNELS();
  const Tensor x = fg::zeros({1000}, {.device = fg::Device::cuda()});
  const Tensor y = fg::zeros({1000}, {.device = fg::Device::cuda()});
  fgc::current_stream().synchronize();
  // A private stream, so a failed capture can't leave a pool stream capturing.
  cudaStream_t raw = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking), cudaSuccess);
  const fgc::Stream side = fgc::Stream::wrap(raw, fgc::current_device());
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(raw, cudaStreamCaptureModeRelaxed), cudaSuccess);
  try {
    const fgc::StreamGuard guard(side);
    x.fill_(5.0);  // no allocations: cudaMalloc can't be captured
    y.copy_(x);
  } catch (...) {
    cudaStreamEndCapture(raw, &graph);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(raw);
    throw;
  }
  ASSERT_EQ(cudaStreamEndCapture(raw, &graph), cudaSuccess);
  std::size_t num_nodes = 0;
  EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 2u);
  EXPECT_EQ(x.to_vector(), std::vector<float>(1000, 0.0f));  // captured, not run

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  EXPECT_EQ(cudaGraphLaunch(exec, raw), cudaSuccess);
  side.synchronize();
  EXPECT_EQ(y.to_vector(), std::vector<float>(1000, 5.0f));
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(raw);
}

TEST_F(Streams, OpsOnASideStreamMatchTheReference) {
  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::StreamGuard guard(side);
  // Odd sizes: matmul pads into temporaries, which are allocated on the side stream.
  const Tensor a = ref::random_cuda({67, 33}, 1);
  const Tensor b = ref::random_cuda({33, 45}, 2);
  const Tensor c = fg::matmul(a, b);
  EXPECT_TRUE(ref::close(c.to_vector(), ref::matmul(a.to_vector(), b.to_vector(), 67, 33, 45),
                         1e-5, 1e-4));
  const Tensor s = fg::log_softmax(c, 1);
  EXPECT_TRUE(ref::close(s.to_vector(), ref::log_softmax(c.to_vector(), fg::Shape{67, 45}, 1),
                         1e-5, 1e-5));
  const Tensor t = c.t() + 1.0f;  // non-contiguous input
  const std::vector<float> ct = ref::gather(c.to_vector(), fg::Shape{45, 67}, {1, 45});
  std::vector<float> expected(ct.size());
  for (std::size_t i = 0; i < ct.size(); ++i) expected[i] = ct[i] + 1.0f;
  EXPECT_EQ(t.to_vector(), expected);
}

TEST_F(Streams, BackwardRunsOnTheCurrentStream) {
  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::StreamGuard guard(side);
  const Tensor x = ref::random_cuda({5, 7}, 3).requires_grad_();
  fg::sum(x * x).backward();
  const std::vector<float> xs = x.to_vector();
  std::vector<float> expected(xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i) expected[i] = 2.0f * xs[i];
  EXPECT_EQ(x.grad().to_vector(), expected);
}

// Nothing inside a Gate may free device memory: without caching, cudaFree waits for the
// whole device, including the gated stream.
TEST_F(Streams, WaitOrdersWorkAcrossStreams) {
  SKIP_IF_SYNC_KERNELS();
  const fgc::Stream producer = fgc::Stream::from_pool();
  const fgc::Stream consumer = fgc::Stream::from_pool();
  ASSERT_NE(producer, consumer);
  const Tensor x = fg::zeros({4096}, {.device = fg::Device::cuda()});
  const Tensor y = fg::zeros({4096}, {.device = fg::Device::cuda()});
  fgc::current_stream().synchronize();
  fgc::record_stream(x, producer);
  fgc::record_stream(x, consumer);
  fgc::record_stream(y, consumer);
  {
    Gate gate(producer);
    {
      const fgc::StreamGuard guard(producer);
      x.fill_(3.0);
    }
    consumer.wait(producer);
    {
      const fgc::StreamGuard guard(consumer);
      y.copy_(x);  // must see the fill
    }
    EXPECT_FALSE(consumer.query());  // waits for the gated producer
    gate.open();
  }
  const fgc::StreamGuard guard(consumer);
  EXPECT_EQ(y.to_vector(), std::vector<float>(4096, 3.0f));
}

TEST_F(Streams, EventsCaptureQueuedWork) {
  fgc::Event never;
  EXPECT_FALSE(never.recorded());
  EXPECT_TRUE(never.query());
  never.synchronize();  // no-op

  const fgc::Stream side = fgc::Stream::from_pool();
  fgc::Event event;
  {
    Gate gate(side);
    event.record(side);
    EXPECT_TRUE(event.recorded());
    EXPECT_EQ(event.device(), side.device());
    EXPECT_FALSE(event.query());
    gate.open();
    event.synchronize();
    EXPECT_TRUE(event.query());
  }
  fgc::Event moved = std::move(event);
  EXPECT_TRUE(moved.recorded());
  EXPECT_FALSE(event.recorded());  // NOLINT(bugprone-use-after-move)
}

TEST_F(Streams, TimingEventsMeasureElapsedTime) {
  fgc::Event start(true), stop(true);
  start.record();
  const Tensor y = fg::exp(ref::random_cuda({1 << 20}, 4));
  stop.record();
  EXPECT_GE(start.elapsed_ms(stop), 0.0f);  // waits for `stop`
  fgc::Event untimed;
  untimed.record();
  EXPECT_THROW((void)untimed.elapsed_ms(stop), fg::Error);

  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::StreamGuard guard(side);
  fgc::EventTimer timer;  // on the current stream
  timer.start();
  const Tensor z = fg::exp(y);
  timer.stop();
  EXPECT_GE(timer.elapsed_ms(), 0.0f);
}

// ---- Caching allocator ----------------------------------------------------------------

class StreamAllocator : public Streams {
 protected:
  void SetUp() override {
    Streams::SetUp();
    if (IsSkipped()) return;
    fgc::empty_cache();
  }
};

TEST_F(StreamAllocator, BlocksAreCachedPerStream) {
  SKIP_IF_NO_CACHING();
  const fgc::Stream side = fgc::Stream::from_pool();
  void* side_ptr = nullptr;
  {
    const fgc::StreamGuard guard(side);
    side_ptr = gpu_storage(kMiB).data();  // freed into the side stream's cache
  }
  const fgc::MemoryStats before = fgc::memory_stats();
  const fg::Storage on_default = gpu_storage(kMiB);
  EXPECT_NE(on_default.data(), side_ptr);
  EXPECT_EQ(fgc::memory_stats().num_cuda_mallocs, before.num_cuda_mallocs + 1);

  const fgc::StreamGuard guard(side);
  const fg::Storage on_side = gpu_storage(kMiB);
  EXPECT_EQ(on_side.data(), side_ptr);
  EXPECT_EQ(fgc::memory_stats().num_cache_hits, before.num_cache_hits + 1);
}

TEST_F(StreamAllocator, RecordedBlockWaitsForTheStream) {
  SKIP_IF_NO_CACHING();
  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::MemoryStats start = fgc::memory_stats();
  std::optional<Tensor> t = fg::empty({1024}, {.device = fg::Device::cuda()});
  void* ptr = t->storage().data();
  {
    Gate gate(side);
    fgc::record_stream(*t, side);
    fgc::record_stream(*t, side);  // recording twice is fine
    t.reset();                     // pending until the side stream passes this point
    EXPECT_EQ(fgc::memory_stats().allocated_bytes, start.allocated_bytes);
    {
      const fg::Storage other = gpu_storage(4096);
      EXPECT_NE(other.data(), ptr);
    }
    gate.open();
    side.synchronize();
  }
  // The pending block is cached at the next allocation and reused.
  EXPECT_EQ(gpu_storage(4096).data(), ptr);

  // Without record_stream, the block is reused right away (the caller's responsibility).
  std::optional<Tensor> u = fg::empty({1024}, {.device = fg::Device::cuda()});
  void* u_ptr = u->storage().data();
  u.reset();
  EXPECT_EQ(gpu_storage(4096).data(), u_ptr);
}

TEST_F(StreamAllocator, EmptyCacheReleasesPendingBlocks) {
  const fgc::Stream side = fgc::Stream::from_pool();
  const fgc::MemoryStats start = fgc::memory_stats();
  {
    const Tensor t = fg::empty({1 << 20}, {.device = fg::Device::cuda()});
    fgc::record_stream(t, side);
  }
  fgc::empty_cache();  // waits for the side stream (idle here)
  const fgc::MemoryStats after = fgc::memory_stats();
  EXPECT_EQ(after.reserved_bytes, start.reserved_bytes);
  EXPECT_EQ(after.allocated_bytes, start.allocated_bytes);
}

TEST_F(StreamAllocator, RecordStreamIgnoresTensorsWithoutDeviceMemory) {
  const fgc::Stream side = fgc::Stream::from_pool();
  fgc::record_stream(fg::zeros({3}), side);                                  // CPU
  fgc::record_stream(fg::empty({0}, {.device = fg::Device::cuda()}), side);  // no elements
  const Tensor t = fg::zeros({8}, {.device = fg::Device::cuda()});
  fgc::record_stream(t, fgc::current_stream());  // the allocation stream: nothing to do
  EXPECT_THROW(fgc::record_stream(Tensor(), side), fg::Error);
}

}  // namespace
