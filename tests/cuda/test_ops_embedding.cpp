#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "reference.h"

namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;

// Random row numbers in [0, rows) as a CUDA tensor of `shape`.
Tensor random_indices(const fg::Shape& shape, std::int64_t rows, std::uint64_t seed) {
  std::mt19937_64 engine(seed);
  std::uniform_int_distribution<std::int64_t> dist(0, rows - 1);
  std::vector<float> values(static_cast<std::size_t>(ref::count(shape)));
  for (float& v : values) v = static_cast<float>(dist(engine));
  return fg::tensor(values, shape, fg::Device::cuda());
}

// Compares embedding(weight, indices) with the reference. A gather copies values, so the
// comparison is exact.
void check(const Tensor& weight, const Tensor& indices) {
  const Tensor out = fg::embedding(weight, indices);
  fg::Shape expected_shape = indices.shape();
  expected_shape.push_back(weight.size(1));
  EXPECT_EQ(out.shape(), expected_shape);
  EXPECT_TRUE(out.device().is_cuda());
  EXPECT_TRUE(out.is_contiguous());
  EXPECT_TRUE(ref::close(out.to_vector(),
                         ref::embedding(weight.to_vector(), weight.size(0), weight.size(1),
                                        indices.to_vector()),
                         0.0, 0.0))
      << fg::describe(weight) << " looked up by " << fg::describe(indices);
}

TEST(EmbeddingOp, IndexShapes) {
  SKIP_IF_NO_CUDA();
  const Tensor weight = ref::random_cuda({10, 7}, 1);
  check(weight, random_indices({5}, 10, 2));
  check(weight, random_indices({3, 4}, 10, 3));
  check(weight, random_indices({2, 3, 4}, 10, 4));
  check(weight, random_indices({}, 10, 5));  // 0-dim index -> one row [7]
  check(weight, random_indices({1}, 10, 6));
}

TEST(EmbeddingOp, EmptyInputs) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({10, 7}, 7), random_indices({0}, 10, 8));
  check(ref::random_cuda({10, 7}, 9), random_indices({3, 0}, 10, 10));
  check(ref::random_cuda({10, 0}, 11), random_indices({4}, 10, 12));  // dim 0
}

TEST(EmbeddingOp, SizesAroundTheBlockSize) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 20;
  for (const std::int64_t dim : {1, 3, 255, 256, 257, 1000}) {
    const Tensor weight = ref::random_cuda({50, dim}, seed++);
    check(weight, random_indices({33}, 50, seed++));
  }
  check(ref::random_cuda({1, 1}, seed), random_indices({1}, 1, seed + 1));
}

TEST(EmbeddingOp, ManyLookups) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({1000, 64}, 30), random_indices({64, 512}, 1000, 31));
}

TEST(EmbeddingOp, RepeatedIndices) {
  SKIP_IF_NO_CUDA();
  const Tensor weight = ref::random_cuda({4, 3}, 40);
  check(weight, fg::tensor({2, 2, 0, 2, 3, 3}, {2, 3}, fg::Device::cuda()));
}

TEST(EmbeddingOp, NonContiguousInputs) {
  SKIP_IF_NO_CUDA();
  const Tensor weight_t = ref::random_cuda({6, 12}, 50).t();  // [12, 6], column-major
  ASSERT_FALSE(weight_t.is_contiguous());
  check(weight_t, random_indices({5}, 12, 51));
  const Tensor weight_slice = ref::random_cuda({20, 9}, 52).slice(1, 1, 9, 2);  // [20, 4]
  check(weight_slice, random_indices({3, 2}, 20, 53));
  const Tensor indices_t = random_indices({4, 6}, 20, 54).t();
  ASSERT_FALSE(indices_t.is_contiguous());
  check(weight_slice, indices_t);
  check(weight_slice, random_indices({1, 5}, 20, 55).expand({3, 5}));  // stride 0
}

TEST(EmbeddingOp, InvalidIndicesGiveNan) {
  SKIP_IF_NO_CUDA();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const Tensor weight = ref::random_cuda({4, 2}, 60);
  // -1, 4 (== rows), 1.5, NaN and inf have no row; 0 and 3 do.
  check(weight, fg::tensor({0, -1, 4, 1.5f, nan, inf, -inf, 3}, fg::Device::cuda()));
}

TEST(EmbeddingOp, RejectsBadArguments) {
  SKIP_IF_NO_CUDA();
  const Tensor weight = ref::random_cuda({4, 2}, 70);
  const Tensor idx = fg::tensor({0, 1}, fg::Device::cuda());
  EXPECT_THROW(fg::embedding(ref::random_cuda({8}, 71), idx), fg::Error);        // 1-D weight
  EXPECT_THROW(fg::embedding(ref::random_cuda({2, 2, 2}, 72), idx), fg::Error);  // 3-D weight
  EXPECT_THROW(fg::embedding(weight.cpu(), idx), fg::Error);
  EXPECT_THROW(fg::embedding(weight, idx.cpu()), fg::Error);
  EXPECT_THROW(fg::embedding(weight, Tensor()), fg::Error);
  EXPECT_THROW(fg::embedding(weight, fg::zeros({1, 1, 1, 1, 1, 1, 1, 1}, {.device = fg::Device::cuda()})),
               fg::Error);  // 8 index dims would give a 9-D result
  EXPECT_THROW(fg::embedding(weight, idx.detach().requires_grad_()), fg::Error);
}

}  // namespace
