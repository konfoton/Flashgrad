#include "flashgrad/data/dataset.h"

#include <gtest/gtest.h>

#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/random.h"
#include "flashgrad/cuda/runtime.h"

namespace {

using flashgrad::Device;
using flashgrad::Shape;
using flashgrad::Tensor;
using flashgrad::data::Example;
using flashgrad::data::TensorDataset;
using flashgrad::data::TokenWindowDataset;

TEST(TensorDataset, ExamplesAreRows) {
  const Tensor data = flashgrad::arange(12.0).view({4, 3});
  const Tensor targets = flashgrad::tensor({10.0F, 11.0F, 12.0F, 13.0F});
  const TensorDataset dataset(data, targets);
  EXPECT_EQ(dataset.size(), 4);
  for (std::int64_t i = 0; i < 4; ++i) {
    const Example example = dataset.get(i);
    EXPECT_EQ(example.data.shape(), (Shape{3}));
    EXPECT_EQ(example.data.to_vector(), data[i].to_vector());
    EXPECT_EQ(example.target.dim(), 0);
    EXPECT_EQ(example.target.item(), 10.0F + static_cast<float>(i));
  }
}

TEST(TensorDataset, SharesStorage) {
  const Tensor data = flashgrad::zeros({2, 2});
  const Tensor targets = flashgrad::zeros({2});
  const TensorDataset dataset(data, targets);
  EXPECT_TRUE(dataset.get(1).data.storage().is_same(data.storage()));
  EXPECT_TRUE(dataset.get(1).target.storage().is_same(targets.storage()));
}

TEST(TensorDataset, NonContiguousData) {
  const Tensor data = flashgrad::arange(6.0).view({3, 2}).t();  // [2, 3], strides {1, 2}
  const TensorDataset dataset(data, flashgrad::zeros({2}));
  EXPECT_EQ(dataset.get(0).data.to_vector(), (std::vector<float>{0, 2, 4}));
  EXPECT_EQ(dataset.get(1).data.to_vector(), (std::vector<float>{1, 3, 5}));
}

TEST(TensorDataset, Empty) {
  const TensorDataset dataset(flashgrad::zeros({0, 3}), flashgrad::zeros({0}));
  EXPECT_EQ(dataset.size(), 0);
  EXPECT_THROW(dataset.get(0), flashgrad::Error);
}

TEST(TensorDataset, DropsAutogradHistory) {
  const Tensor data = flashgrad::zeros({2, 2}).requires_grad_();
  const TensorDataset dataset(data, flashgrad::zeros({2}));
  EXPECT_FALSE(dataset.data().requires_grad());
  EXPECT_FALSE(dataset.get(0).data.requires_grad());
}

TEST(TensorDataset, IndexOutOfRange) {
  const TensorDataset dataset(flashgrad::zeros({2, 2}), flashgrad::zeros({2}));
  EXPECT_THROW(dataset.get(2), flashgrad::Error);
  EXPECT_THROW(dataset.get(-1), flashgrad::Error);
}

TEST(TensorDataset, RejectsBadTensors) {
  EXPECT_THROW(TensorDataset(Tensor(), flashgrad::zeros({2})), flashgrad::Error);
  EXPECT_THROW(TensorDataset(flashgrad::zeros({2, 2}), Tensor()), flashgrad::Error);
  // Different numbers of examples.
  EXPECT_THROW(TensorDataset(flashgrad::zeros({2, 2}), flashgrad::zeros({3})), flashgrad::Error);
  // No example dimension.
  EXPECT_THROW(TensorDataset(flashgrad::zeros({}), flashgrad::zeros({})), flashgrad::Error);
}

TEST(TensorDataset, RejectsCudaTensors) {
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available";
  const Tensor on_device = flashgrad::zeros({2, 2}, {.device = Device::cuda()});
  EXPECT_THROW(TensorDataset(on_device, flashgrad::zeros({2})), flashgrad::Error);
  EXPECT_THROW(TensorDataset(flashgrad::zeros({2, 2}), on_device), flashgrad::Error);
}

// ---- TokenWindowDataset ---------------------------------------------------------------

TEST(TokenWindowDataset, ExamplesAreShiftedWindows) {
  const Tensor tokens = flashgrad::arange(10.0);  // 0, 1, ..., 9
  const TokenWindowDataset dataset(tokens, 3);
  EXPECT_EQ(dataset.size(), 7);
  for (std::int64_t i = 0; i < dataset.size(); ++i) {
    const Example example = dataset.get(i);
    const float t = static_cast<float>(i);
    EXPECT_EQ(example.data.shape(), (Shape{3}));
    EXPECT_EQ(example.target.shape(), (Shape{3}));
    EXPECT_EQ(example.data.to_vector(), (std::vector<float>{t, t + 1, t + 2}));
    EXPECT_EQ(example.target.to_vector(), (std::vector<float>{t + 1, t + 2, t + 3}));
  }
}

TEST(TokenWindowDataset, SharesStorage) {
  const Tensor tokens = flashgrad::arange(5.0);
  const TokenWindowDataset dataset(tokens, 2);
  EXPECT_TRUE(dataset.get(1).data.storage().is_same(tokens.storage()));
  EXPECT_TRUE(dataset.get(1).target.storage().is_same(tokens.storage()));
}

TEST(TokenWindowDataset, ShortSequences) {
  // Exactly block_size + 1 tokens make one window; block_size or fewer make none.
  EXPECT_EQ(TokenWindowDataset(flashgrad::arange(4.0), 3).size(), 1);
  EXPECT_EQ(TokenWindowDataset(flashgrad::arange(3.0), 3).size(), 0);
  EXPECT_EQ(TokenWindowDataset(flashgrad::zeros({0}), 3).size(), 0);
  // block_size 1: pairs of consecutive tokens.
  const TokenWindowDataset pairs(flashgrad::arange(3.0), 1);
  EXPECT_EQ(pairs.size(), 2);
  EXPECT_EQ(pairs.get(1).data.to_vector(), (std::vector<float>{1}));
  EXPECT_EQ(pairs.get(1).target.to_vector(), (std::vector<float>{2}));
}

TEST(TokenWindowDataset, NonContiguousTokens) {
  const Tensor tokens = flashgrad::arange(12.0).view({6, 2}).select(1, 0);  // 0, 2, ..., 10
  const TokenWindowDataset dataset(tokens, 2);
  EXPECT_EQ(dataset.size(), 4);
  EXPECT_EQ(dataset.get(3).data.to_vector(), (std::vector<float>{6, 8}));
  EXPECT_EQ(dataset.get(3).target.to_vector(), (std::vector<float>{8, 10}));
}

// Every count of tokens from too few to several windows, for strides below, at and above
// block_size: example i is the window starting at i * stride, and the last one is the last
// whose target fits.
TEST(TokenWindowDataset, StridedWindows) {
  const std::int64_t block = 3;
  for (const std::int64_t stride : {1, 2, 3, 5}) {
    for (std::int64_t n = 0; n <= 14; ++n) {
      SCOPED_TRACE(::testing::Message() << "stride " << stride << ", " << n << " tokens");
      const TokenWindowDataset dataset(flashgrad::arange(static_cast<double>(n)), block, stride);
      EXPECT_EQ(dataset.stride(), stride);
      std::int64_t expected = 0;  // windows whose target fits, counted by brute force
      for (std::int64_t start = 0; start + block + 1 <= n; start += stride) ++expected;
      ASSERT_EQ(dataset.size(), expected);
      for (std::int64_t i = 0; i < dataset.size(); ++i) {
        const Example example = dataset.get(i);
        const auto s = static_cast<float>(i * stride);
        EXPECT_EQ(example.data.to_vector(), (std::vector<float>{s, s + 1, s + 2}));
        EXPECT_EQ(example.target.to_vector(), (std::vector<float>{s + 1, s + 2, s + 3}));
      }
      EXPECT_THROW(dataset.get(dataset.size()), flashgrad::Error);
    }
  }
}

// With stride == block_size the windows tile the sequence: every token but the last of each
// window's span is a data token exactly once.
TEST(TokenWindowDataset, StrideBlockSizeIsOnePass) {
  const TokenWindowDataset dataset(flashgrad::arange(13.0), 4, 4);  // windows at 0, 4, 8
  ASSERT_EQ(dataset.size(), 3);
  std::vector<float> seen;
  for (std::int64_t i = 0; i < dataset.size(); ++i) {
    const std::vector<float> data = dataset.get(i).data.to_vector();
    seen.insert(seen.end(), data.begin(), data.end());
  }
  EXPECT_EQ(seen, flashgrad::arange(12.0).to_vector());
}

TEST(TokenWindowDataset, RejectsBadArguments) {
  EXPECT_THROW(TokenWindowDataset(Tensor(), 2), flashgrad::Error);
  EXPECT_THROW(TokenWindowDataset(flashgrad::zeros({2, 2}), 1), flashgrad::Error);
  EXPECT_THROW(TokenWindowDataset(flashgrad::zeros({5}), 0), flashgrad::Error);
  EXPECT_THROW(TokenWindowDataset(flashgrad::zeros({5}), 2, 0), flashgrad::Error);
  EXPECT_THROW(TokenWindowDataset(flashgrad::zeros({5}), 2, -1), flashgrad::Error);
  const TokenWindowDataset dataset(flashgrad::arange(5.0), 2);
  EXPECT_THROW(dataset.get(3), flashgrad::Error);
  EXPECT_THROW(dataset.get(-1), flashgrad::Error);
}

TEST(TokenWindowDataset, DropsAutogradHistory) {
  const TokenWindowDataset dataset(flashgrad::zeros({4}).requires_grad_(), 2);
  EXPECT_FALSE(dataset.tokens().requires_grad());
  EXPECT_FALSE(dataset.get(0).data.requires_grad());
}

TEST(TokenWindowDataset, RejectsCudaTensors) {
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available";
  EXPECT_THROW(TokenWindowDataset(flashgrad::zeros({4}, {.device = Device::cuda()}), 2),
               flashgrad::Error);
}

}  // namespace
