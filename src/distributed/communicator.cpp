#include "flashgrad/distributed/communicator.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "core/checks.h"
#include "cuda/collectives.h"
#include "flashgrad/core/device.h"
#include "flashgrad/core/dtype.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/cuda/stream.h"

// Ring collectives, one host thread driving every rank.
//
// Every step, rank r runs a kernel (or, with the staged transport, a peer copy and a kernel)
// on its stream that reads one chunk of the previous rank's memory and combines it into its
// own. All ranks do this at once on different chunks. Within a step, no rank writes memory that
// another rank reads in the same step (the chunk schedules below guarantee it), so the only
// synchronization needed is a barrier between steps: event waits between neighbouring streams,
// on the GPU, without blocking the host.
namespace flashgrad::distributed {

namespace {

// Chunk c of n elements split into `count` nearly equal chunks: elements
// [offset, offset + size). Multiplying before dividing keeps the remainder, so sizes differ by
// at most one and the chunks cover all elements; some are empty when n < count.
struct Chunk {
  std::int64_t offset;
  std::int64_t size;
};

Chunk chunk(std::size_t c, std::int64_t n, std::size_t count) {
  const auto i = static_cast<std::int64_t>(c);
  const auto parts = static_cast<std::int64_t>(count);
  const std::int64_t first = i * n / parts;
  return {first, (i + 1) * n / parts - first};
}

// Reduce-scatter step s (0 <= s < N - 1): rank r adds its predecessor's partial sum of this
// chunk to its own. The chunk a partial sum belongs to moves one rank along the ring per step,
// gaining one rank's contribution each time, so after the last step rank r holds the full sum
// of chunk r. Never negative before the modulo: r - 2 - s >= -N.
std::size_t reduce_chunk(std::size_t r, std::size_t s, std::size_t n_ranks) {
  return (r + n_ranks - 2 - s) % n_ranks;
}

// All-gather step s: rank r copies this chunk from its predecessor, which has it complete.
// Rank r starts with chunk r, so step 0 brings chunk r - 1 and step s chunk r - 1 - s.
std::size_t gather_chunk(std::size_t r, std::size_t s, std::size_t n_ranks) {
  return (r + n_ranks - 1 - s) % n_ranks;
}

// Whether the memory of two contiguous tensors overlaps.
bool overlaps(const Tensor& a, const Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0 || a.device() != b.device()) return false;
  const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data_ptr());
  const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data_ptr());
  return a_begin < b_begin + b.nbytes() && b_begin < a_begin + a.nbytes();
}

// Throws if a[i] and b[j] share memory for any i != j, or also for i == j with `same_rank`.
void check_disjoint(const char* op, const char* a_name, const std::vector<Tensor>& a,
                    const char* b_name, const std::vector<Tensor>& b, bool same_rank) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    for (std::size_t j = 0; j < b.size(); ++j) {
      if ((i != j || same_rank) && overlaps(a[i], b[j])) {
        FG_THROW(op, ": ", a_name, "[", i, "] and ", b_name, "[", j, "] share memory (",
                 describe(a[i]), " and ", describe(b[j]), "); every rank needs its own buffers");
      }
    }
  }
}

}  // namespace

// Construction and accessors

Communicator::Communicator(const std::vector<Device>& devices, CommunicatorOptions options) {
  FG_CHECK(!devices.empty(), "Communicator: needs at least one device");
  const int count = cuda::device_count();
  for (std::size_t r = 0; r < devices.size(); ++r) {
    FG_CHECK(devices[r].is_cuda() && devices[r].index() < count, "Communicator: rank ", r,
             " has device ", devices[r], ", expected a CUDA device (", count, " available)");
  }
  ranks_.reserve(devices.size());
  for (std::size_t r = 0; r < devices.size(); ++r) {
    const int device = devices[r].index();
    const int prev_device = devices[(r + devices.size() - 1) % devices.size()].index();
    const bool peer_access = cuda::detail::can_access_peer(device, prev_device);
    FG_CHECK(peer_access || options.transport != Transport::Direct,
             "Communicator: Transport::Direct needs peer access from cuda:", device, " (rank ", r,
             ") to cuda:", prev_device,
             " (its predecessor in the ring), which this system doesn't allow; use "
             "Transport::Auto or Transport::Staged");
    const bool direct = peer_access && options.transport != Transport::Staged;
    if (direct) cuda::detail::enable_peer_access(device, prev_device);
    ranks_.push_back(
        Rank{devices[r], cuda::Stream::from_pool(device), direct, cuda::Event(), cuda::Event()});
  }
}

const Communicator::Rank& Communicator::rank_at(int rank, const char* op) const {
  FG_CHECK(rank >= 0 && rank < size(), "Communicator::", op, ": rank ", rank,
           " is out of range for ", size(), " rank(s)");
  return ranks_[static_cast<std::size_t>(rank)];
}

const Device& Communicator::device(int rank) const { return rank_at(rank, "device").device; }

const cuda::Stream& Communicator::stream(int rank) const { return rank_at(rank, "stream").stream; }

bool Communicator::direct(int rank) const { return rank_at(rank, "direct").direct; }

void Communicator::check_tensors(const char* op, const char* name,
                                 const std::vector<Tensor>& tensors) const {
  FG_CHECK(tensors.size() == ranks_.size(), op, ": expected ", ranks_.size(), " ", name,
           " (one per rank), got ", tensors.size());
  for (std::size_t r = 0; r < tensors.size(); ++r) {
    const Tensor& t = tensors[r];
    FG_CHECK(t.defined(), op, ": ", name, "[", r, "] is undefined");
    FG_CHECK(t.device() == ranks_[r].device, op, ": ", name, "[", r, "] is ", describe(t),
             ", expected it on ", ranks_[r].device, " (the device of rank ", r, ")");
    FG_CHECK(t.dtype() == DType::Float32, op, ": ", name, "[", r, "] is ", describe(t),
             ", only float32 is supported");
    FG_CHECK(t.is_contiguous(), op, ": ", name, "[", r, "] must be contiguous, got ", describe(t),
             " with strides ", to_string(t.strides()));
    FG_CHECK(t.shape() == tensors.front().shape(), op, ": ", name, "[", r, "] has shape ",
             to_string(t.shape()), ", but ", name, "[0] has shape ",
             to_string(tensors.front().shape()));
  }
}

// Ordering
//
// Rank r's stream reads two ranks' memory, its own and its predecessor's, and writes only its
// own; its successor's stream is the only other one that reads r's memory.

// Before an operation: rank r's stream waits for the work queued so far on the current streams
// of its own device and of its predecessor's device, which produce the data it reads (its own
// tensors, and the predecessor's in the first step) and may still be using its own memory.
// The tensors are recorded on the rank streams, so the caching allocator doesn't hand their
// memory out again while the operation still uses it.
void Communicator::start(std::initializer_list<const std::vector<Tensor>*> tensor_lists) {
  for (Rank& rank : ranks_) rank.ready.record(cuda::current_stream(rank.device.index()));
  for (std::size_t r = 0; r < ranks_.size(); ++r) {
    ranks_[r].stream.wait(ranks_[r].ready);
    ranks_[r].stream.wait(ranks_[prev(r)].ready);
    for (const std::vector<Tensor>* tensors : tensor_lists) {
      cuda::record_stream((*tensors)[r], ranks_[r].stream);
    }
  }
}

// Between ring steps: rank r's stream waits until both neighbours have finished the step. Its
// predecessor has then written what r reads next, and its successor no longer reads the memory
// r writes next.
void Communicator::barrier() {
  for (Rank& rank : ranks_) rank.step.record(rank.stream);
  for (std::size_t r = 0; r < ranks_.size(); ++r) {
    ranks_[r].stream.wait(ranks_[prev(r)].step);
    if (next(r) != prev(r)) ranks_[r].stream.wait(ranks_[next(r)].step);
  }
}

// After the last step's barrier, rank r's stream has also waited for its successor, so once it
// gets there no stream uses r's memory anymore. Later work on the current stream of r's device
// waits for that point, and so does the reuse of r's tensors' memory: when they're freed, the
// caching allocator waits for the work queued on the stream they were recorded on (start).
void Communicator::finish() {
  for (Rank& rank : ranks_) {
    rank.step.record(rank.stream);
    cuda::current_stream(rank.device.index()).wait(rank.step);
  }
}

// Ring steps

void Communicator::accumulate_from_prev(std::size_t r, float* dst, const float* remote,
                                        std::int64_t n, const Tensor& staging) {
  const Rank& rank = ranks_[r];
  const int device = rank.device.index();
  if (rank.direct) {
    cuda::detail::ring_accumulate(dst, remote, n, device, rank.stream.handle());
  } else {
    cuda::detail::copy_peer(staging.data_ptr(), device, remote, ranks_[prev(r)].device.index(), n,
                            rank.stream.handle());
    cuda::detail::ring_accumulate(dst, staging.data_ptr(), n, device, rank.stream.handle());
  }
}

void Communicator::add_from_prev(std::size_t r, float* out, const float* remote, const float* local,
                                 std::int64_t n, const Tensor& staging) {
  const Rank& rank = ranks_[r];
  const int device = rank.device.index();
  if (rank.direct) {
    cuda::detail::ring_add(out, remote, local, n, device, rank.stream.handle());
  } else {
    cuda::detail::copy_peer(staging.data_ptr(), device, remote, ranks_[prev(r)].device.index(), n,
                            rank.stream.handle());
    cuda::detail::ring_add(out, staging.data_ptr(), local, n, device, rank.stream.handle());
  }
}

void Communicator::copy_from_prev(std::size_t r, float* dst, const float* remote, std::int64_t n) {
  const Rank& rank = ranks_[r];
  const int device = rank.device.index();
  if (rank.direct) {
    cuda::detail::ring_copy(dst, remote, n, device, rank.stream.handle());
  } else {
    cuda::detail::copy_peer(dst, device, remote, ranks_[prev(r)].device.index(), n,
                            rank.stream.handle());
  }
}

// Allocated with the rank's stream current, so the caching allocator caches the memory under
// that stream and reuses it only for work queued there later, after this operation's last
// barrier (by which the successor, which may read it, is done too).
Tensor Communicator::scratch(std::size_t r, std::int64_t n) const {
  const cuda::StreamGuard guard(ranks_[r].stream);
  return empty({n}, {.device = ranks_[r].device});
}

std::vector<Tensor> Communicator::staging_buffers(std::int64_t n) const {
  std::vector<Tensor> buffers(ranks_.size());
  for (std::size_t r = 0; r < ranks_.size(); ++r) {
    if (!ranks_[r].direct) buffers[r] = scratch(r, n);
  }
  return buffers;
}

// Collectives

void Communicator::all_reduce(const std::vector<Tensor>& tensors) {
  const char* const op = "all_reduce";
  check_tensors(op, "tensors", tensors);
  for (const Tensor& t : tensors) detail::check_in_place(op, t);
  check_disjoint(op, "tensors", tensors, "tensors", tensors, /*same_rank=*/false);
  const std::size_t n_ranks = ranks_.size();
  const std::int64_t n = tensors.front().numel();
  if (n == 0 || n_ranks == 1) return;

  start({&tensors});
  const auto parts = static_cast<std::int64_t>(n_ranks);
  const std::vector<Tensor> staging = staging_buffers((n + parts - 1) / parts);  // largest chunk
  // Reduce-scatter, in place: afterwards rank r holds the full sum of chunk r.
  for (std::size_t s = 0; s + 1 < n_ranks; ++s) {
    for (std::size_t r = 0; r < n_ranks; ++r) {
      const Chunk c = chunk(reduce_chunk(r, s, n_ranks), n, n_ranks);
      accumulate_from_prev(r, tensors[r].data_ptr() + c.offset,
                           tensors[prev(r)].data_ptr() + c.offset, c.size, staging[r]);
    }
    barrier();
  }
  // All-gather, in place: the finished chunks travel around the ring.
  for (std::size_t s = 0; s + 1 < n_ranks; ++s) {
    for (std::size_t r = 0; r < n_ranks; ++r) {
      const Chunk c = chunk(gather_chunk(r, s, n_ranks), n, n_ranks);
      copy_from_prev(r, tensors[r].data_ptr() + c.offset, tensors[prev(r)].data_ptr() + c.offset,
                     c.size);
    }
    barrier();
  }
  finish();
}

void Communicator::reduce_scatter(const std::vector<Tensor>& inputs,
                                  const std::vector<Tensor>& outputs) {
  const char* const op = "reduce_scatter";
  check_tensors(op, "inputs", inputs);
  check_tensors(op, "outputs", outputs);
  const std::size_t n_ranks = ranks_.size();
  const std::int64_t n = outputs.front().numel();
  FG_CHECK(inputs.front().numel() == static_cast<std::int64_t>(n_ranks) * n, op,
           ": each input needs ", n_ranks,
           " (the number of ranks) times as many elements as "
           "each output, got inputs of shape ",
           to_string(inputs.front().shape()), " and outputs of shape ",
           to_string(outputs.front().shape()));
  for (std::size_t r = 0; r < n_ranks; ++r) detail::check_in_place(op, outputs[r], &inputs[r]);
  check_disjoint(op, "outputs", outputs, "outputs", outputs, /*same_rank=*/false);
  check_disjoint(op, "outputs", outputs, "inputs", inputs, /*same_rank=*/true);
  if (n == 0) return;

  start({&inputs, &outputs});
  if (n_ranks == 1) {
    cuda::detail::ring_copy(outputs[0].data_ptr(), inputs[0].data_ptr(), n,
                            ranks_[0].device.index(), ranks_[0].stream.handle());
    finish();
    return;
  }
  // The inputs stay unchanged, so the partial sums travel in scratch buffers. In step s rank r
  // writes partial[r][s % 2] while its successor reads partial[r][(s - 1) % 2]; the first step
  // reads the predecessor's input instead, and the last one writes into the output.
  const std::size_t slots = std::min<std::size_t>(2, n_ranks - 2);
  std::vector<std::array<Tensor, 2>> partial(n_ranks);
  for (std::size_t r = 0; r < n_ranks; ++r) {
    for (std::size_t i = 0; i < slots; ++i) partial[r][i] = scratch(r, n);
  }
  const std::vector<Tensor> staging = staging_buffers(n);
  for (std::size_t s = 0; s + 1 < n_ranks; ++s) {
    const bool last = s + 2 == n_ranks;
    for (std::size_t r = 0; r < n_ranks; ++r) {
      const std::int64_t offset = static_cast<std::int64_t>(reduce_chunk(r, s, n_ranks)) * n;
      const float* remote =
          s == 0 ? inputs[prev(r)].data_ptr() + offset : partial[prev(r)][(s - 1) % 2].data_ptr();
      float* out = last ? outputs[r].data_ptr() : partial[r][s % 2].data_ptr();
      add_from_prev(r, out, remote, inputs[r].data_ptr() + offset, n, staging[r]);
    }
    barrier();
  }
  finish();
}

void Communicator::all_gather(const std::vector<Tensor>& inputs,
                              const std::vector<Tensor>& outputs) {
  const char* const op = "all_gather";
  check_tensors(op, "inputs", inputs);
  check_tensors(op, "outputs", outputs);
  const std::size_t n_ranks = ranks_.size();
  const std::int64_t n = inputs.front().numel();
  FG_CHECK(outputs.front().numel() == static_cast<std::int64_t>(n_ranks) * n, op,
           ": each output needs ", n_ranks,
           " (the number of ranks) times as many elements as "
           "each input, got inputs of shape ",
           to_string(inputs.front().shape()), " and outputs of shape ",
           to_string(outputs.front().shape()));
  for (std::size_t r = 0; r < n_ranks; ++r) detail::check_in_place(op, outputs[r], &inputs[r]);
  check_disjoint(op, "outputs", outputs, "outputs", outputs, /*same_rank=*/false);
  // In place: inputs[r] is rank r's own slice of outputs[r]. Any other overlap is an error.
  std::vector<bool> in_place(n_ranks, false);
  for (std::size_t r = 0; r < n_ranks; ++r) {
    in_place[r] =
        n > 0 && inputs[r].data_ptr() == outputs[r].data_ptr() + static_cast<std::int64_t>(r) * n;
  }
  for (std::size_t i = 0; i < n_ranks; ++i) {
    for (std::size_t j = 0; j < n_ranks; ++j) {
      if (!(i == j && in_place[i]) && overlaps(inputs[i], outputs[j])) {
        FG_THROW(op, ": inputs[", i, "] and outputs[", j, "] share memory (", describe(inputs[i]),
                 " and ", describe(outputs[j]),
                 "); an input may only be its own rank's slice of "
                 "that rank's output");
      }
    }
  }
  if (n == 0) return;

  start({&inputs, &outputs});
  // Every rank's own input goes into its output first; the first step then copies the
  // predecessor's input (not its output, which may not be written yet).
  for (std::size_t r = 0; r < n_ranks; ++r) {
    if (in_place[r]) continue;
    cuda::detail::ring_copy(outputs[r].data_ptr() + static_cast<std::int64_t>(r) * n,
                            inputs[r].data_ptr(), n, ranks_[r].device.index(),
                            ranks_[r].stream.handle());
  }
  for (std::size_t s = 0; s + 1 < n_ranks; ++s) {
    for (std::size_t r = 0; r < n_ranks; ++r) {
      const std::int64_t offset = static_cast<std::int64_t>(gather_chunk(r, s, n_ranks)) * n;
      const float* remote =
          s == 0 ? inputs[prev(r)].data_ptr() : outputs[prev(r)].data_ptr() + offset;
      copy_from_prev(r, outputs[r].data_ptr() + offset, remote, n);
    }
    barrier();
  }
  finish();
}

void Communicator::broadcast(const std::vector<Tensor>& tensors, int root) {
  const char* const op = "broadcast";
  check_tensors(op, "tensors", tensors);
  FG_CHECK(root >= 0 && root < size(), op, ": root ", root, " is out of range for ", size(),
           " rank(s)");
  for (const Tensor& t : tensors) detail::check_in_place(op, t);
  check_disjoint(op, "tensors", tensors, "tensors", tensors, /*same_rank=*/false);
  const std::size_t n_ranks = ranks_.size();
  const std::int64_t n = tensors.front().numel();
  if (n == 0 || n_ranks == 1) return;

  start({&tensors});
  // The rank at distance d >= 1 from the root along the ring copies chunk k from its
  // predecessor in step k + d - 1, right after the predecessor got it, so the chunks follow
  // each other around the ring: N chunks over N - 1 hops take N + (N - 1) - 1 steps.
  const auto from_root = static_cast<std::size_t>(root);
  for (std::size_t s = 0; s + 2 < 2 * n_ranks; ++s) {
    for (std::size_t r = 0; r < n_ranks; ++r) {
      const std::size_t d = (r + n_ranks - from_root) % n_ranks;
      if (d == 0 || s + 1 < d || s + 1 - d >= n_ranks) continue;
      const Chunk c = chunk(s + 1 - d, n, n_ranks);
      copy_from_prev(r, tensors[r].data_ptr() + c.offset, tensors[prev(r)].data_ptr() + c.offset,
                     c.size);
    }
    barrier();
  }
  finish();
}

}  // namespace flashgrad::distributed
