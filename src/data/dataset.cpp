#include "flashgrad/data/dataset.h"

#include "flashgrad/core/error.h"

namespace flashgrad::data {

TensorDataset::TensorDataset(const Tensor& data, const Tensor& targets) {
  FG_CHECK(data.defined() && targets.defined(), "TensorDataset: got an undefined tensor");
  FG_CHECK(data.device().is_cpu() && targets.device().is_cpu(),
           "TensorDataset: tensors must be on the CPU (the DataLoader moves batches to the "
           "device), got ",
           describe(data), " and ", describe(targets));
  FG_CHECK(data.dim() >= 1 && targets.dim() >= 1,
           "TensorDataset: tensors need a leading example dimension, got ", describe(data),
           " and ", describe(targets));
  FG_CHECK(data.size(0) == targets.size(0), "TensorDataset: ", describe(data), " and ",
           describe(targets), " hold different numbers of examples");
  data_ = data.detach();
  targets_ = targets.detach();
}

std::int64_t TensorDataset::size() const { return data_.size(0); }

Example TensorDataset::get(std::int64_t index) const {
  FG_CHECK(index >= 0 && index < size(), "TensorDataset: index ", index,
           " out of range for a dataset of ", size(), " examples");
  return {data_.select(0, index), targets_.select(0, index)};
}

TokenWindowDataset::TokenWindowDataset(const Tensor& tokens, std::int64_t block_size,
                                       std::int64_t stride)
    : block_size_(block_size), stride_(stride) {
  FG_CHECK(tokens.defined(), "TokenWindowDataset: got an undefined tensor");
  FG_CHECK(tokens.device().is_cpu() && tokens.dim() == 1,
           "TokenWindowDataset: tokens must be a 1-D CPU tensor, got ", describe(tokens));
  FG_CHECK(block_size > 0, "TokenWindowDataset: block_size must be positive, got ", block_size);
  FG_CHECK(stride > 0, "TokenWindowDataset: stride must be positive, got ", stride);
  tokens_ = tokens.detach();
}

std::int64_t TokenWindowDataset::size() const {
  // The last window starts at most at numel - block_size - 1, so that its target fits.
  return tokens_.numel() > block_size_ ? (tokens_.numel() - block_size_ - 1) / stride_ + 1 : 0;
}

Example TokenWindowDataset::get(std::int64_t index) const {
  FG_CHECK(index >= 0 && index < size(), "TokenWindowDataset: index ", index,
           " out of range for a dataset of ", size(), " windows");
  const std::int64_t start = index * stride_;
  return {tokens_.slice(0, start, start + block_size_),
          tokens_.slice(0, start + 1, start + block_size_ + 1)};
}

}  // namespace flashgrad::data
