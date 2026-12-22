#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <ostream>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/device.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/allocator.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/cuda/stream.h"
#include "flashgrad/distributed/communicator.h"
#include "reference.h"

// distributed::Communicator: the ring collectives against host references, on ranks simulated
// on one GPU (both transports) and, when there are several GPUs, on real ones; the ordering
// with the current streams and the caching allocator; argument checks.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

#define SKIP_IF_FEWER_THAN_2_GPUS() \
  if (flashgrad::cuda::device_count() < 2) GTEST_SKIP() << "needs at least 2 CUDA devices"

// FLASHGRAD_SYNC_KERNELS synchronizes the device after every kernel, which never returns while a
// Gate holds a stream back.
#ifdef FLASHGRAD_SYNC_KERNELS
#define SKIP_IF_SYNC_KERNELS() GTEST_SKIP() << "FLASHGRAD_SYNC_KERNELS synchronizes the device"
#else
#define SKIP_IF_SYNC_KERNELS() static_cast<void>(0)
#endif

// Without caching, every free is a cudaFree, which waits for the device and so for a Gate.
#define SKIP_IF_NO_CACHING() \
  if (!flashgrad::cuda::caching_enabled()) GTEST_SKIP() << "FLASHGRAD_NO_CACHING is set"

namespace fg = flashgrad;
namespace fgc = flashgrad::cuda;
namespace dist = flashgrad::distributed;
using dist::Transport;
using fg::Device;
using fg::Shape;
using fg::Tensor;

// Sums of up to 8 standard normal values: the float result may differ from the double
// reference by a few ulps of the summands.
constexpr double kRtol = 1e-5;
constexpr double kAtol = 1e-5;

// Element counts per rank: empty, single, fewer than the ranks, sizes that aren't multiples of
// the block size or of the number of ranks, and large enough for several blocks per chunk.
const std::vector<std::int64_t> kSizes = {0, 1, 3, 5, 257, 1000, 4099, 100003};

// Holds back all later work on a stream until open() (or destruction): a host function queued
// on the stream blocks until then. Makes "not run yet" deterministic. As in test_stream.cpp.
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

const char* name(Transport transport) {
  switch (transport) {
    case Transport::Auto:
      return "auto";
    case Transport::Direct:
      return "direct";
    case Transport::Staged:
      return "staged";
  }
  return "?";
}

std::vector<Device> same_gpu(int ranks) { return std::vector<Device>(ranks, Device::cuda(0)); }

// n standard normal values per rank, different for every rank and every n.
std::vector<std::vector<float>> random_values(std::size_t ranks, std::int64_t n,
                                              std::uint64_t seed) {
  std::vector<std::vector<float>> values;
  for (std::size_t r = 0; r < ranks; ++r) {
    fg::Generator gen(seed * 1000 + static_cast<std::uint64_t>(n) * 16 + r);
    values.push_back(fg::randn({n}, {}, &gen).to_vector());
  }
  return values;
}

// values[r] on devices[r], with `shape`.
std::vector<Tensor> to_devices(const std::vector<std::vector<float>>& values,
                               const std::vector<Device>& devices, const Shape& shape) {
  std::vector<Tensor> tensors;
  for (std::size_t r = 0; r < devices.size(); ++r) {
    tensors.push_back(fg::tensor(values[r], shape, devices[r]));
  }
  return tensors;
}

// Tensors of `shape` filled with NaN, so elements an operation doesn't write stand out.
std::vector<Tensor> nan_tensors(const std::vector<Device>& devices, const Shape& shape) {
  std::vector<Tensor> tensors;
  for (const Device& device : devices) {
    tensors.push_back(
        fg::full(shape, std::numeric_limits<double>::quiet_NaN(), {.device = device}));
  }
  return tensors;
}

// Elementwise sum over ranks of values[q][offset + i] for i < n, in double.
std::vector<float> sum_over_ranks(const std::vector<std::vector<float>>& values,
                                  std::int64_t offset, std::int64_t n) {
  std::vector<float> out(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (const std::vector<float>& v : values) sum += v[static_cast<std::size_t>(offset + i)];
    out[static_cast<std::size_t>(i)] = static_cast<float>(sum);
  }
  return out;
}

std::vector<float> slice(const std::vector<float>& v, std::int64_t offset, std::int64_t n) {
  return {v.begin() + offset, v.begin() + offset + n};
}

// ---- Reference checks, for any device list --------------------------------------------------

void expect_all_reduce(dist::Communicator& comm, const std::vector<Device>& devices,
                       const Shape& shape, std::uint64_t seed) {
  const std::int64_t n = ref::count(shape);
  const auto values = random_values(devices.size(), n, seed);
  const std::vector<Tensor> tensors = to_devices(values, devices, shape);
  comm.all_reduce(tensors);
  const std::vector<float> first = tensors[0].to_vector();
  EXPECT_TRUE(ref::close(first, sum_over_ranks(values, 0, n), kRtol, kAtol));
  // Every chunk is summed by one rank and copied to the others: identical on every rank.
  for (std::size_t r = 1; r < tensors.size(); ++r) {
    EXPECT_EQ(tensors[r].to_vector(), first) << "rank " << r;
  }
}

// Each input has `ranks` times as many elements as an output of `out_shape`, as [ranks * n].
void expect_reduce_scatter(dist::Communicator& comm, const std::vector<Device>& devices,
                           const Shape& out_shape, std::uint64_t seed) {
  const auto ranks = static_cast<std::int64_t>(devices.size());
  const std::int64_t n = ref::count(out_shape);
  const auto values = random_values(devices.size(), ranks * n, seed);
  const std::vector<Tensor> inputs = to_devices(values, devices, {ranks * n});
  const std::vector<Tensor> outputs = nan_tensors(devices, out_shape);
  comm.reduce_scatter(inputs, outputs);
  for (std::size_t r = 0; r < devices.size(); ++r) {
    const auto offset = static_cast<std::int64_t>(r) * n;
    EXPECT_TRUE(ref::close(outputs[r].to_vector(), sum_over_ranks(values, offset, n), kRtol, kAtol))
        << "rank " << r;
    EXPECT_EQ(inputs[r].to_vector(), values[r]) << "input of rank " << r << " changed";
  }
}

void expect_all_gather(dist::Communicator& comm, const std::vector<Device>& devices,
                       const Shape& in_shape, std::uint64_t seed) {
  const auto ranks = static_cast<std::int64_t>(devices.size());
  const std::int64_t n = ref::count(in_shape);
  const auto values = random_values(devices.size(), n, seed);
  const std::vector<Tensor> inputs = to_devices(values, devices, in_shape);
  const std::vector<Tensor> outputs = nan_tensors(devices, {ranks * n});
  comm.all_gather(inputs, outputs);
  std::vector<float> expected;
  for (const std::vector<float>& v : values) expected.insert(expected.end(), v.begin(), v.end());
  for (std::size_t r = 0; r < devices.size(); ++r) {
    EXPECT_EQ(outputs[r].to_vector(), expected) << "rank " << r;  // copies only: exact
    EXPECT_EQ(inputs[r].to_vector(), values[r]) << "input of rank " << r << " changed";
  }
}

void expect_broadcast(dist::Communicator& comm, const std::vector<Device>& devices,
                      const Shape& shape, int root, std::uint64_t seed) {
  const auto values = random_values(devices.size(), ref::count(shape), seed);
  const std::vector<Tensor> tensors = to_devices(values, devices, shape);
  comm.broadcast(tensors, root);
  for (std::size_t r = 0; r < devices.size(); ++r) {
    EXPECT_EQ(tensors[r].to_vector(), values[static_cast<std::size_t>(root)]) << "rank " << r;
  }
}

// ---- Ranks simulated on one GPU -------------------------------------------------------------

struct SimulatedCase {
  int ranks;
  Transport transport;
};

void PrintTo(const SimulatedCase& c, std::ostream* os) {
  *os << c.ranks << " ranks, " << name(c.transport);
}

class SimulatedRanks : public ::testing::TestWithParam<SimulatedCase> {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }

  std::vector<Device> devices() const { return same_gpu(GetParam().ranks); }
  dist::Communicator communicator() const {
    return dist::Communicator(devices(), {.transport = GetParam().transport});
  }
};

TEST_P(SimulatedRanks, ChoosesTheTransport) {
  const dist::Communicator comm = communicator();
  ASSERT_EQ(comm.size(), GetParam().ranks);
  for (int r = 0; r < comm.size(); ++r) {
    EXPECT_EQ(comm.device(r), Device::cuda(0));
    EXPECT_EQ(comm.stream(r).device(), 0);
    EXPECT_FALSE(comm.stream(r).is_default());
    // On one GPU, the direct transport is always possible.
    EXPECT_EQ(comm.direct(r), GetParam().transport == Transport::Direct);
  }
}

TEST_P(SimulatedRanks, AllReduceMatchesReference) {
  dist::Communicator comm = communicator();
  for (const std::int64_t n : kSizes) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    expect_all_reduce(comm, devices(), {n}, 1);
  }
}

TEST_P(SimulatedRanks, ReduceScatterMatchesReference) {
  dist::Communicator comm = communicator();
  for (const std::int64_t n : kSizes) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    expect_reduce_scatter(comm, devices(), {n}, 2);
  }
}

TEST_P(SimulatedRanks, AllGatherMatchesReference) {
  dist::Communicator comm = communicator();
  for (const std::int64_t n : kSizes) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    expect_all_gather(comm, devices(), {n}, 3);
  }
}

TEST_P(SimulatedRanks, AllGatherInPlace) {
  dist::Communicator comm = communicator();
  const std::int64_t ranks = GetParam().ranks;
  for (const std::int64_t n : {std::int64_t{1}, std::int64_t{1000}, std::int64_t{4099}}) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    // Each rank's input is its own slice of its output; the rest of the output is garbage.
    const auto values = random_values(static_cast<std::size_t>(ranks), ranks * n, 4);
    const std::vector<Tensor> outputs = to_devices(values, devices(), {ranks * n});
    std::vector<Tensor> inputs;
    std::vector<float> expected;
    for (std::int64_t r = 0; r < ranks; ++r) {
      inputs.push_back(outputs[static_cast<std::size_t>(r)].slice(0, r * n, (r + 1) * n));
      const std::vector<float> own = slice(values[static_cast<std::size_t>(r)], r * n, n);
      expected.insert(expected.end(), own.begin(), own.end());
    }
    comm.all_gather(inputs, outputs);
    for (std::size_t r = 0; r < outputs.size(); ++r) {
      EXPECT_EQ(outputs[r].to_vector(), expected) << "rank " << r;
    }
  }
}

TEST_P(SimulatedRanks, BroadcastMatchesRoot) {
  dist::Communicator comm = communicator();
  const int ranks = GetParam().ranks;
  for (const int root : {0, ranks / 2, ranks - 1}) {
    for (const std::int64_t n : kSizes) {
      SCOPED_TRACE(::testing::Message() << "root = " << root << ", n = " << n);
      expect_broadcast(comm, devices(), {n}, root, 5);
    }
  }
}

TEST_P(SimulatedRanks, AcceptsAnyShape) {
  dist::Communicator comm = communicator();
  expect_all_reduce(comm, devices(), {3, 5, 7}, 6);
  expect_reduce_scatter(comm, devices(), {4, 5}, 7);
  expect_all_gather(comm, devices(), {2, 3}, 8);
  expect_broadcast(comm, devices(), {3, 1, 4}, 0, 9);
}

// Many operations queued back to back, each depending on ops queued on the current stream
// between them, without the host waiting: exact small integers, so any misordering shows.
TEST_P(SimulatedRanks, BackToBackOperationsStayOrdered) {
  dist::Communicator comm = communicator();
  const int ranks = GetParam().ranks;
  const std::int64_t n = 100003;
  std::vector<Tensor> tensors;
  for (int r = 0; r < ranks; ++r) tensors.push_back(fg::full({n}, r, {.device = Device::cuda()}));
  const double total = ranks * (ranks - 1) / 2.0;  // sum of 0 .. ranks - 1
  for (int i = 0; i < 20; ++i) {
    comm.all_reduce(tensors);  // every element: total
    for (int r = 0; r < ranks; ++r) tensors[static_cast<std::size_t>(r)].sub_(total - r);  // r
    comm.broadcast(tensors, i % ranks);  // every element: the root's rank
    for (int r = 0; r < ranks; ++r) {
      tensors[static_cast<std::size_t>(r)].add_(r - i % ranks);  // back to r
    }
  }
  comm.all_reduce(tensors);
  for (std::size_t r = 0; r < tensors.size(); ++r) {
    EXPECT_TRUE(ref::close(tensors[r].to_vector(), std::vector<float>(static_cast<std::size_t>(n),
                                                                      static_cast<float>(total))))
        << "rank " << r;
  }
}

std::vector<SimulatedCase> simulated_cases() {
  std::vector<SimulatedCase> cases;
  for (const int ranks : {1, 2, 3, 4, 7}) {
    for (const Transport transport : {Transport::Direct, Transport::Staged}) {
      cases.push_back({ranks, transport});
    }
  }
  return cases;
}

INSTANTIATE_TEST_SUITE_P(Communicator, SimulatedRanks, ::testing::ValuesIn(simulated_cases()));

// ---- Ordering with the current streams and the caching allocator ---------------------------

class CommunicatorOrdering : public ::testing::Test {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }

  const std::vector<Device> devices_ = same_gpu(2);
  const std::int64_t n_ = std::int64_t{1} << 20;
};

TEST_F(CommunicatorOrdering, WaitsForTheInputsOnTheCurrentStream) {
  SKIP_IF_SYNC_KERNELS();
  dist::Communicator comm(devices_, {.transport = Transport::Direct});
  const std::vector<Tensor> tensors = nan_tensors(devices_, {n_});
  {
    // The inputs are written on the current stream, held back until the collective is queued.
    Gate gate(fgc::current_stream());
    tensors[0].fill_(1.0);
    tensors[1].fill_(2.0);
    comm.all_reduce(tensors);
    gate.open();
  }
  for (const Tensor& t : tensors) {
    EXPECT_EQ(t.to_vector(), std::vector<float>(static_cast<std::size_t>(n_), 3.0f));
  }
}

TEST_F(CommunicatorOrdering, LaterWorkOnTheCurrentStreamWaits) {
  SKIP_IF_SYNC_KERNELS();
  dist::Communicator comm(devices_, {.transport = Transport::Direct});
  const std::vector<Tensor> tensors = {fg::full({n_}, 1.0, {.device = Device::cuda()}),
                                       fg::full({n_}, 2.0, {.device = Device::cuda()})};
  // Allocated up front: nothing inside a Gate may allocate or free device memory, which
  // could wait for the gated stream.
  const Tensor copy = fg::zeros({n_}, {.device = Device::cuda()});
  {
    Gate gate(comm.stream(0));  // rank 0's part of the collective can't start yet
    comm.all_reduce(tensors);
    copy.copy_(tensors[0]);  // on the current stream: must wait for the collective
    gate.open();
  }
  EXPECT_EQ(copy.to_vector(), std::vector<float>(static_cast<std::size_t>(n_), 3.0f));
}

TEST_F(CommunicatorOrdering, TensorsAreRecordedOnTheRankStreams) {
  SKIP_IF_SYNC_KERNELS();
  SKIP_IF_NO_CACHING();
  dist::Communicator comm(devices_, {.transport = Transport::Direct});
  // Allocated on a side stream: freed, their memory goes back to that stream's cache, whose
  // later work isn't ordered after the collective.
  const fgc::Stream side = fgc::Stream::from_pool();
  std::vector<Tensor> tensors;
  {
    const fgc::StreamGuard guard(side);
    tensors = {fg::full({n_}, 1.0, {.device = Device::cuda()}),
               fg::full({n_}, 2.0, {.device = Device::cuda()})};
  }
  fgc::current_stream().wait(side);  // the collective waits for the current stream
  {
    Gate gate(comm.stream(0));  // rank 0 hasn't read rank 1's tensor yet
    comm.all_reduce(tensors);
    const void* freed = tensors[1].storage().data();
    tensors[1] = Tensor();  // freed while rank 0 still has to read it
    {
      // Allocating and freeing inside the Gate is fine with caching on: no cudaFree.
      const fgc::StreamGuard guard(side);
      const Tensor reused = fg::full({n_}, 100.0, {.device = Device::cuda()});
      EXPECT_NE(reused.storage().data(), freed);  // held back until the rank streams are done
    }
    gate.open();
  }
  EXPECT_EQ(tensors[0].to_vector(), std::vector<float>(static_cast<std::size_t>(n_), 3.0f));
}

// ---- Real GPUs --------------------------------------------------------------------------------

std::vector<Device> to_devices(const std::vector<int>& gpus) {
  std::vector<Device> devices;
  for (const int gpu : gpus) devices.push_back(Device::cuda(gpu));
  return devices;
}

void expect_all_collectives(const std::vector<Device>& devices, Transport transport) {
  SCOPED_TRACE(::testing::Message() << devices.size() << " ranks, " << name(transport));
  dist::Communicator comm(devices, {.transport = transport});
  for (const std::int64_t n : kSizes) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    expect_all_reduce(comm, devices, {n}, 11);
    expect_reduce_scatter(comm, devices, {n}, 12);
    expect_all_gather(comm, devices, {n}, 13);
    expect_broadcast(comm, devices, {n}, 0, 14);
    expect_broadcast(comm, devices, {n}, comm.size() - 1, 15);
  }
}

bool peer_access(int a, int b) {
  int can_access = 0;
  EXPECT_EQ(cudaDeviceCanAccessPeer(&can_access, a, b), cudaSuccess);
  return can_access != 0;
}

TEST(CommunicatorMultiGpu, OneRankPerGpu) {
  SKIP_IF_FEWER_THAN_2_GPUS();
  std::vector<int> gpus;
  for (int d = 0; d < fgc::device_count(); ++d) gpus.push_back(d);
  expect_all_collectives(to_devices(gpus), Transport::Auto);
  expect_all_collectives(to_devices(gpus), Transport::Staged);
}

TEST(CommunicatorMultiGpu, SeveralRanksPerGpu) {
  SKIP_IF_FEWER_THAN_2_GPUS();
  // Neighbours on the same GPU and on different ones.
  expect_all_collectives(to_devices({0, 0, 1, 1}), Transport::Auto);
  expect_all_collectives(to_devices({0, 1, 0, 1}), Transport::Auto);
  expect_all_collectives(to_devices({0, 1, 1}), Transport::Staged);
}

TEST(CommunicatorMultiGpu, DirectTransportNeedsPeerAccess) {
  SKIP_IF_FEWER_THAN_2_GPUS();
  const std::vector<Device> devices = to_devices({0, 1});
  if (peer_access(0, 1) && peer_access(1, 0)) {
    const dist::Communicator comm(devices, {.transport = Transport::Direct});
    EXPECT_TRUE(comm.direct(0));
    EXPECT_TRUE(comm.direct(1));
    expect_all_collectives(devices, Transport::Direct);
  } else {
    EXPECT_THROW(dist::Communicator(devices, {.transport = Transport::Direct}), fg::Error);
    const dist::Communicator comm(devices, {.transport = Transport::Auto});  // falls back
    EXPECT_FALSE(comm.direct(0) && comm.direct(1));
  }
}

TEST(CommunicatorMultiGpu, RejectsTensorsOnAnotherRanksDevice) {
  SKIP_IF_FEWER_THAN_2_GPUS();
  dist::Communicator comm(to_devices({0, 1}), {.transport = Transport::Staged});
  const Tensor a = fg::zeros({4}, {.device = Device::cuda(0)});
  const Tensor b = fg::zeros({4}, {.device = Device::cuda(0)});
  EXPECT_THROW(comm.all_reduce({a, b}), fg::Error);
}

// ---- Argument checks --------------------------------------------------------------------------

class CommunicatorChecks : public ::testing::Test {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }

  static Tensor gpu_zeros(const Shape& shape) {
    return fg::zeros(shape, {.device = Device::cuda()});
  }
};

TEST_F(CommunicatorChecks, RejectsInvalidDevices) {
  EXPECT_THROW(dist::Communicator({}), fg::Error);
  EXPECT_THROW(dist::Communicator({Device::cpu()}), fg::Error);
  EXPECT_THROW(dist::Communicator({Device::cuda(0), Device::cuda(fgc::device_count())}), fg::Error);
  const dist::Communicator comm(same_gpu(2));
  EXPECT_THROW(comm.device(2), fg::Error);
  EXPECT_THROW(comm.stream(-1), fg::Error);
  EXPECT_THROW(comm.direct(2), fg::Error);
}

TEST_F(CommunicatorChecks, RejectsMismatchedTensors) {
  dist::Communicator comm(same_gpu(2));
  const Tensor a = gpu_zeros({4, 6});
  const Tensor b = gpu_zeros({4, 6});
  EXPECT_THROW(comm.all_reduce({a}), fg::Error);                         // one per rank
  EXPECT_THROW(comm.all_reduce({a, b, gpu_zeros({4, 6})}), fg::Error);   // one per rank
  EXPECT_THROW(comm.all_reduce({a, Tensor()}), fg::Error);               // undefined
  EXPECT_THROW(comm.all_reduce({a, fg::zeros({4, 6})}), fg::Error);      // CPU
  EXPECT_THROW(comm.all_reduce({a, gpu_zeros({6, 4})}), fg::Error);      // shapes differ
  EXPECT_THROW(comm.all_reduce({a, gpu_zeros({6, 4}).t()}), fg::Error);  // not contiguous
  EXPECT_THROW(comm.broadcast({a, b}, 2), fg::Error);                    // no such root
  EXPECT_THROW(comm.broadcast({a, b}, -1), fg::Error);
  // Element counts (an input has 2 times as many as an output, or the other way round), shapes.
  EXPECT_THROW(comm.reduce_scatter({a, b}, {gpu_zeros({3}), gpu_zeros({3})}), fg::Error);
  EXPECT_THROW(comm.all_gather({a, b}, {gpu_zeros({24}), gpu_zeros({24})}), fg::Error);
  EXPECT_THROW(comm.reduce_scatter({a, b}, {gpu_zeros({12}), gpu_zeros({2, 6})}), fg::Error);
  EXPECT_NO_THROW(comm.reduce_scatter({a, b}, {gpu_zeros({2, 6}), gpu_zeros({2, 6})}));
  EXPECT_NO_THROW(comm.all_gather({a, b}, {gpu_zeros({8, 6}), gpu_zeros({8, 6})}));
}

TEST_F(CommunicatorChecks, RejectsSharedMemory) {
  dist::Communicator comm(same_gpu(2));
  const Tensor a = gpu_zeros({8});
  EXPECT_THROW(comm.all_reduce({a, a}), fg::Error);
  EXPECT_THROW(comm.all_reduce({a.slice(0, 0, 4), a.slice(0, 2, 6)}), fg::Error);
  EXPECT_NO_THROW(comm.all_reduce({a.slice(0, 0, 4), a.slice(0, 4, 8)}));  // disjoint views
  EXPECT_THROW(comm.broadcast({a, a}, 0), fg::Error);

  // reduce_scatter: outputs may share memory with nothing; inputs may share among themselves.
  const Tensor in = gpu_zeros({8});
  EXPECT_NO_THROW(comm.reduce_scatter({in, in}, {gpu_zeros({4}), gpu_zeros({4})}));
  EXPECT_THROW(comm.reduce_scatter({in, gpu_zeros({8})}, {in.slice(0, 0, 4), gpu_zeros({4})}),
               fg::Error);
  const Tensor out = gpu_zeros({4});
  EXPECT_THROW(comm.reduce_scatter({in, gpu_zeros({8})}, {out, out}), fg::Error);

  // all_gather: an input may only be its own rank's slice of that rank's output.
  const Tensor o0 = gpu_zeros({8});
  const Tensor o1 = gpu_zeros({8});
  EXPECT_NO_THROW(comm.all_gather({o0.slice(0, 0, 4), o1.slice(0, 4, 8)}, {o0, o1}));
  EXPECT_THROW(comm.all_gather({o0.slice(0, 4, 8), gpu_zeros({4})}, {o0, o1}), fg::Error);
  EXPECT_THROW(comm.all_gather({o1.slice(0, 0, 4), gpu_zeros({4})}, {o0, o1}), fg::Error);
  EXPECT_THROW(comm.all_gather({gpu_zeros({4}), gpu_zeros({4})}, {o0, o0}), fg::Error);
}

TEST_F(CommunicatorChecks, RejectsTensorsThatRequireGrad) {
  dist::Communicator comm(same_gpu(2));
  const Tensor w = gpu_zeros({4}).requires_grad_();
  const Tensor b = gpu_zeros({4});
  EXPECT_THROW(comm.all_reduce({w, b}), fg::Error);
  EXPECT_THROW(comm.broadcast({w, b}, 1), fg::Error);
  EXPECT_THROW(comm.all_gather({w, b}, {gpu_zeros({8}), gpu_zeros({8})}), fg::Error);
  const fg::NoGradGuard no_grad;  // parameter updates, as in an optimizer step
  EXPECT_NO_THROW(comm.all_reduce({w, b}));
}

}  // namespace
