#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "flashgrad/core/tensor.h"
#include "flashgrad/distributed/communicator.h"

namespace flashgrad::distributed {

struct DataParallelOptions {
  // Gradients are copied into flat buffers of up to this many floats (16 MB) and all-reduced
  // one buffer at a time, so a model of many small tensors costs a few collectives per step,
  // not one per tensor. A parameter larger than a bucket gets a bucket of its own.
  std::int64_t bucket_numel = std::int64_t{1} << 22;
};

// Data-parallel training over the ranks of a Communicator, like torch's DistributedDataParallel
// in one process: every rank holds a replica of the same model on its own device and trains it
// on its own share of each batch. After the backward pass, average_gradients() replaces every
// gradient by its mean over the ranks, so each replica's optimizer takes the same step and the
// replicas stay identical.
//
//   std::vector<std::shared_ptr<nn::GPT>> models;          // models[r] on comm.device(r)
//   std::vector<std::vector<Tensor>> parameters;
//   for (const auto& m : models) parameters.push_back(m->parameters());
//   distributed::DataParallel dp(comm, parameters);
//   dp.broadcast_parameters();                             // every replica starts like rank 0
//   for (...) {
//     for (int r = 0; r < comm.size(); ++r) models[r]->forward(x[r]) ... .backward();
//     dp.average_gradients();
//     for (auto& optimizer : optimizers) optimizer.step();
//   }
//
// With gradient accumulation, call backward() for every micro-batch and average_gradients()
// once, after the last one; scale each micro-batch's loss by 1 / micro-batches, as on one GPU.
// The communication doesn't overlap with the backward pass: it runs after it, on the
// Communicator's streams, and later work on the ranks' current streams waits for it. Nothing
// blocks the host.
//
// The Communicator must outlive this object, and only one thread at a time may use either.
class DataParallel {
 public:
  // parameters[r] lists the parameters of rank r's replica, on comm.device(r). Every rank lists
  // the same number of parameters with the same shapes, in the same order.
  DataParallel(Communicator& comm, std::vector<std::vector<Tensor>> parameters,
               DataParallelOptions options = {});

  // Copies the parameters of rank `root` into every other replica, e.g. once before training,
  // since the replicas are initialized with different random numbers.
  void broadcast_parameters(int root = 0);

  // Replaces each parameter's gradient on every rank by the mean of that gradient over the
  // ranks. A parameter without a gradient on some ranks counts as a zero gradient there and gets
  // one (the mean); one without a gradient on any rank keeps none.
  void average_gradients();

  int size() const noexcept { return comm_->size(); }
  // Number of flat buffers per rank (collectives per call).
  std::size_t num_buckets() const noexcept { return buckets_.size(); }

 private:
  // Consecutive parameters [begin, end) of every rank's list, numel floats in all; parameter i
  // sits at offsets_[i] in the bucket.
  struct Bucket {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::int64_t numel = 0;
    std::vector<Tensor> flat;  // one [numel] buffer per rank, allocated on first use
  };

  // The bucket's flat buffers, allocated on the ranks' devices the first time.
  const std::vector<Tensor>& flat(Bucket& bucket);

  Communicator* comm_;
  std::vector<std::vector<Tensor>> parameters_;
  std::vector<std::int64_t> offsets_;  // of each parameter in its bucket
  std::vector<Bucket> buckets_;
};

}  // namespace flashgrad::distributed
