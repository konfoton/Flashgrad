#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/stream.h"

namespace flashgrad::distributed {

// How each rank reads the memory of the previous rank in the ring.
enum class Transport {
  // Direct wherever possible (both ranks on one GPU, or peer access between their GPUs),
  // otherwise Staged.
  Auto,
  // Kernels on the rank's GPU read the previous rank's memory directly, over NVLink or PCIe.
  // The constructor throws if two neighbouring GPUs have no peer access (GeForce cards usually
  // have it only over an NVLink bridge).
  Direct,
  // The copy engines first copy the previous rank's data into the rank's own memory (through
  // host memory when the GPUs have no peer access), then a local kernel uses it. Works between
  // any two GPUs, but is slower.
  Staged,
};

struct CommunicatorOptions {
  Transport transport = Transport::Auto;
};

// Collective operations over a group of ranks, each with its own CUDA device, all driven by
// one host thread in one process, so every rank's memory is visible to the others. Several
// ranks may share a GPU, which simulates a multi-GPU group on one card: the algorithms and the
// synchronization are the same, only the transfers stay inside one GPU.
//
//   distributed::Communicator comm({Device::cuda(0), Device::cuda(1)});
//   comm.all_reduce({grad0, grad1});  // grad0 on cuda:0 and grad1 on cuda:1 now hold the sum
//
// Every operation takes one tensor per rank, in rank order, on that rank's device. The tensors
// must be contiguous, and the ones an operation writes must not share memory with any other
// tensor of the call (except all_gather's in-place form).
//
// Algorithms: the N ranks form a ring in which rank r receives from rank r - 1 (mod N). The
// data is cut into chunks; in every step each rank combines one chunk from its predecessor
// into its own buffer (adds it, or copies it), all ranks at once on different chunks, so every
// link of the ring is busy. A step starts only when both neighbours of a rank have finished
// the previous one. With n elements per rank, a rank receives about (N - 1) / N * n elements
// per reduce-scatter or all-gather, the minimum for any algorithm.
//
// Streams: each rank's work runs on its own stream (stream(rank)), so it can overlap with
// computation on other streams. An operation first makes those streams wait for the work
// queued so far on the calling thread's current streams of the ranks' devices (which produce
// the inputs), and later work on those current streams waits for the operation, as for any
// other op. Nothing blocks the host.
//
// Not differentiable: like the in-place tensor methods, with grad mode on the operations throw
// for tensors that require grad. Only one thread at a time may use a Communicator.
class Communicator {
 public:
  // One rank per entry of `devices`, which must all be CUDA devices; a device may appear more
  // than once. Enables peer access between neighbouring GPUs for the direct transport.
  explicit Communicator(const std::vector<Device>& devices, CommunicatorOptions options = {});

  Communicator(const Communicator&) = delete;
  Communicator& operator=(const Communicator&) = delete;
  Communicator(Communicator&&) noexcept = default;
  Communicator& operator=(Communicator&&) noexcept = default;

  int size() const noexcept { return static_cast<int>(ranks_.size()); }  // number of ranks
  const Device& device(int rank) const;
  // The stream the rank's part of every operation is queued on.
  const cuda::Stream& stream(int rank) const;
  // Whether the rank reads its predecessor's memory directly (else through a staging copy).
  bool direct(int rank) const;

  // Sums the tensors of all ranks in place: afterwards every tensor holds the elementwise sum,
  // with the same values on every rank. A reduce-scatter followed by an all-gather, in
  // 2 (N - 1) steps.
  void all_reduce(const std::vector<Tensor>& tensors);

  // Each input has N times as many elements as each output (n). Output r receives the sum
  // over all ranks of elements [r * n, (r + 1) * n) of their inputs. The inputs are left
  // unchanged. N - 1 steps.
  void reduce_scatter(const std::vector<Tensor>& inputs, const std::vector<Tensor>& outputs);

  // Each output has N times as many elements as each input (n), and receives all inputs one
  // after another in rank order: elements [q * n, (q + 1) * n) of every output are input q.
  // inputs[r] may be exactly those elements of outputs[r] for q = r (in place). N - 1 steps.
  void all_gather(const std::vector<Tensor>& inputs, const std::vector<Tensor>& outputs);

  // Copies tensors[root] into the tensors of all other ranks. The data travels along the ring
  // in N chunks, pipelined so up to N - 1 of them move at once: 2 (N - 1) steps.
  void broadcast(const std::vector<Tensor>& tensors, int root);

 private:
  struct Rank {
    Device device;
    cuda::Stream stream;  // from the device's stream pool
    bool direct;          // reads the previous rank's memory directly
    cuda::Event ready;    // the inputs are complete on the device's current stream
    cuda::Event step;     // the rank's part of a ring step is done
  };

  std::size_t prev(std::size_t r) const { return (r + ranks_.size() - 1) % ranks_.size(); }
  std::size_t next(std::size_t r) const { return (r + 1) % ranks_.size(); }
  const Rank& rank_at(int rank, const char* op) const;

  void check_tensors(const char* op, const char* name, const std::vector<Tensor>& tensors) const;

  // Ordering with the rest of the library (see the class comment and communicator.cpp).
  void start(std::initializer_list<const std::vector<Tensor>*> tensor_lists);
  void barrier();
  void finish();

  // Rank r's part of a ring step, reading `remote` from the previous rank's memory. `staging`
  // holds at least n floats on r's device when r uses the staged transport.
  void accumulate_from_prev(std::size_t r, float* dst, const float* remote, std::int64_t n,
                            const Tensor& staging);
  void add_from_prev(std::size_t r, float* out, const float* remote, const float* local,
                     std::int64_t n, const Tensor& staging);
  void copy_from_prev(std::size_t r, float* dst, const float* remote, std::int64_t n);

  // n floats on rank r's device, allocated on its stream.
  Tensor scratch(std::size_t r, std::int64_t n) const;
  // scratch(r, n) for every rank that uses the staged transport, undefined for the others.
  std::vector<Tensor> staging_buffers(std::int64_t n) const;

  std::vector<Rank> ranks_;
};

}  // namespace flashgrad::distributed
