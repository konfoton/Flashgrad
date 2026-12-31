#pragma once

#include <cstdint>

#include "flashgrad/core/tensor.h"

namespace flashgrad::data {

// One sample: the input and what the model should predict for it. Both are CPU tensors.
struct Example {
  Tensor data;
  Tensor target;
};

// A collection of examples addressed by index. Datasets hold host data only: a DataLoader
// reads them from worker threads, stacks the examples into batches and moves the batches to
// the device.
class Dataset {
 public:
  virtual ~Dataset() = default;

  virtual std::int64_t size() const = 0;

  // The example at `index`, in [0, size()). Both tensors must be on the CPU, and every index
  // must give the same shapes. Thread safe.
  virtual Example get(std::int64_t index) const = 0;
};

// Examples stored in two tensors: example i is (data[i], targets[i]), returned as views.
class TensorDataset : public Dataset {
 public:
  // CPU tensors with at least one dimension and the same size along dimension 0. The
  // dataset shares their storage (no copy) and drops their autograd history.
  TensorDataset(const Tensor& data, const Tensor& targets);

  std::int64_t size() const override;
  Example get(std::int64_t index) const override;

  const Tensor& data() const noexcept { return data_; }
  const Tensor& targets() const noexcept { return targets_; }

 private:
  Tensor data_;
  Tensor targets_;
};

// Next-token prediction over one long sequence of tokens, e.g. an encoded text: with s = i *
// stride, example i is
//
//   data   = tokens[s     : s + block_size]
//   target = tokens[s + 1 : s + block_size + 1]
//
// both views of `tokens` (no copy), so target[t] is the token that follows data[0 .. t]. A window
// starts every `stride` tokens, as long as its target fits: (tokens.numel() - block_size - 1) /
// stride + 1 examples, 0 when the sequence is too short.
//   - stride 1: every position starts a window. With a shuffling DataLoader each batch holds
//     windows from random positions, like nanoGPT's get_batch (but without replacement within
//     an epoch). An epoch then sees every token block_size times.
//   - stride block_size: the windows don't overlap, so an epoch is one pass over the text, and
//     the dataset has block_size times fewer examples (a large corpus stays a manageable
//     number of indices to shuffle).
class TokenWindowDataset : public Dataset {
 public:
  // `tokens` is a 1-D CPU tensor of token indices stored as floats; block_size and stride must
  // be positive. The dataset shares its storage and drops its autograd history.
  TokenWindowDataset(const Tensor& tokens, std::int64_t block_size, std::int64_t stride = 1);

  std::int64_t size() const override;
  Example get(std::int64_t index) const override;

  const Tensor& tokens() const noexcept { return tokens_; }
  std::int64_t block_size() const noexcept { return block_size_; }
  std::int64_t stride() const noexcept { return stride_; }

 private:
  Tensor tokens_;
  std::int64_t block_size_;
  std::int64_t stride_;
};

}  // namespace flashgrad::data
