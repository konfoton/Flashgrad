#include "flashgrad/distributed/data_parallel.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/distributed/communicator.h"

// Gradients and parameters travel through one flat buffer per bucket and rank: each tensor is
// copied into its slice, the bucket is all-reduced (or broadcast) as a whole, and the slices
// are copied back. All of it is queued on the ranks' current streams and the Communicator's
// streams, which it orders itself (see communicator.h).
namespace flashgrad::distributed {

DataParallel::DataParallel(Communicator& comm, std::vector<std::vector<Tensor>> parameters,
                           DataParallelOptions options)
    : comm_(&comm), parameters_(std::move(parameters)) {
  const auto ranks = static_cast<std::size_t>(comm.size());
  FG_CHECK(parameters_.size() == ranks, "DataParallel: expected one parameter list per rank (",
           ranks, "), got ", parameters_.size());
  FG_CHECK(options.bucket_numel > 0, "DataParallel: bucket_numel must be positive, got ",
           options.bucket_numel);
  const std::vector<Tensor>& first = parameters_.front();
  for (std::size_t r = 0; r < ranks; ++r) {
    const std::vector<Tensor>& list = parameters_[r];
    FG_CHECK(list.size() == first.size(), "DataParallel: rank ", r, " has ", list.size(),
             " parameters, rank 0 has ", first.size());
    for (std::size_t i = 0; i < list.size(); ++i) {
      const Tensor& p = list[i];
      FG_CHECK(p.defined(), "DataParallel: parameter ", i, " of rank ", r, " is undefined");
      FG_CHECK(p.device() == comm.device(static_cast<int>(r)), "DataParallel: parameter ", i,
               " of rank ", r, " is ", describe(p), ", expected it on ",
               comm.device(static_cast<int>(r)), " (the device of rank ", r, ")");
      FG_CHECK(p.shape() == first[i].shape(), "DataParallel: parameter ", i, " has shape ",
               to_string(p.shape()), " on rank ", r, " but ", to_string(first[i].shape()),
               " on rank 0");
      // A replica shared by two ranks would get its gradient copied back twice.
      for (std::size_t q = 0; q < r; ++q) {
        FG_CHECK(!p.storage().is_same(parameters_[q][i].storage()), "DataParallel: parameter ", i,
                 " of ranks ", q, " and ", r,
                 " shares memory; every rank needs its own replica of the model");
      }
    }
  }
  offsets_.resize(first.size());
  for (std::size_t i = 0; i < first.size(); ++i) {
    const std::int64_t n = first[i].numel();
    if (buckets_.empty() ||
        (buckets_.back().numel > 0 && buckets_.back().numel + n > options.bucket_numel)) {
      buckets_.push_back(Bucket{.begin = i, .end = i, .numel = 0, .flat = {}});
    }
    Bucket& bucket = buckets_.back();
    offsets_[i] = bucket.numel;
    bucket.numel += n;
    bucket.end = i + 1;
  }
}

const std::vector<Tensor>& DataParallel::flat(Bucket& bucket) {
  if (bucket.flat.empty()) {
    for (int r = 0; r < size(); ++r) {
      bucket.flat.push_back(empty({bucket.numel}, {.device = comm_->device(r)}));
    }
  }
  return bucket.flat;
}

void DataParallel::broadcast_parameters(int root) {
  FG_CHECK(root >= 0 && root < size(), "DataParallel::broadcast_parameters: root ", root,
           " is out of range for ", size(), " rank(s)");
  if (size() == 1) return;
  const NoGradGuard no_grad;  // the parameters require grad
  const auto root_index = static_cast<std::size_t>(root);
  for (Bucket& bucket : buckets_) {
    const std::vector<Tensor>& buffers = flat(bucket);
    // The slice of parameter i in rank r's buffer, with the parameter's shape.
    const auto slot = [&](std::size_t r, std::size_t i) {
      const Tensor& p = parameters_[r][i];
      return buffers[r].slice(0, offsets_[i], offsets_[i] + p.numel()).view(p.shape());
    };
    for (std::size_t i = bucket.begin; i < bucket.end; ++i) {
      slot(root_index, i).copy_(parameters_[root_index][i]);
    }
    comm_->broadcast(buffers, root);
    for (std::size_t r = 0; r < parameters_.size(); ++r) {
      if (r == root_index) continue;
      for (std::size_t i = bucket.begin; i < bucket.end; ++i) {
        parameters_[r][i].copy_(slot(r, i));
      }
    }
  }
}

void DataParallel::average_gradients() {
  if (size() == 1) return;  // the mean over one rank is the gradient itself
  const NoGradGuard no_grad;
  const double scale = 1.0 / size();
  for (Bucket& bucket : buckets_) {
    // Whether any rank has a gradient for parameter i (all ranks must then end up with one).
    std::vector<bool> has_grad(bucket.end - bucket.begin, false);
    bool any = false;
    for (std::size_t i = bucket.begin; i < bucket.end; ++i) {
      for (const std::vector<Tensor>& list : parameters_) {
        if (list[i].grad().defined()) has_grad[i - bucket.begin] = true;
      }
      any = any || has_grad[i - bucket.begin];
    }
    if (!any) continue;

    const std::vector<Tensor>& buffers = flat(bucket);
    const auto slot = [&](std::size_t r, std::size_t i) {
      const Tensor& p = parameters_[r][i];
      return buffers[r].slice(0, offsets_[i], offsets_[i] + p.numel()).view(p.shape());
    };
    for (std::size_t r = 0; r < parameters_.size(); ++r) {
      for (std::size_t i = bucket.begin; i < bucket.end; ++i) {
        const Tensor grad = parameters_[r][i].grad();
        if (grad.defined()) {
          slot(r, i).copy_(grad);
        } else {
          slot(r, i).zero_();
        }
      }
    }
    comm_->all_reduce(buffers);
    for (std::size_t r = 0; r < parameters_.size(); ++r) {
      buffers[r].mul_(scale);
      for (std::size_t i = bucket.begin; i < bucket.end; ++i) {
        if (!has_grad[i - bucket.begin]) continue;
        const Tensor& p = parameters_[r][i];
        const Tensor grad = p.grad();
        if (grad.defined() && grad.is_contiguous()) {
          grad.copy_(slot(r, i));
        } else {
          // A new tensor, not a view: the buffer is reused next time. Also for a gradient that
          // isn't contiguous, which might be a broadcast view that can't be written elementwise.
          p.set_grad(slot(r, i).clone());
        }
      }
    }
  }
}

}  // namespace flashgrad::distributed
