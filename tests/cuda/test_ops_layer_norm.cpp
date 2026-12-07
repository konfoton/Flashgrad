#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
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

std::vector<float> values_or_empty(const Tensor& t) {
  return t.defined() ? t.to_vector() : std::vector<float>{};
}

// Compares layer_norm(x, weight, bias, eps) with the reference.
void check(const Tensor& x, const Tensor& weight = Tensor(), const Tensor& bias = Tensor(),
           float eps = 1e-5f, double atol = 1e-5) {
  const Tensor out = fg::layer_norm(x, weight, bias, eps);
  EXPECT_EQ(out.shape(), x.shape());
  EXPECT_TRUE(out.device().is_cuda());
  EXPECT_TRUE(out.is_contiguous());
  const std::vector<float> expected = ref::layer_norm(
      x.to_vector(), x.size(-1), values_or_empty(weight), values_or_empty(bias), eps);
  EXPECT_TRUE(ref::close(out.to_vector(), expected, 1e-4, atol))
      << "layer_norm of " << fg::describe(x);
}

// Weight and bias around 1 and 0, so they visibly change the result.
Tensor random_weight(std::int64_t d, std::uint64_t seed) {
  return ref::random_cuda({d}, seed, [](float v) { return 1.0f + 0.5f * v; });
}

TEST(LayerNormOp, WithAndWithoutAffineParameters) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({4, 6, 10}, 1);
  const Tensor w = random_weight(10, 2);
  const Tensor b = ref::random_cuda({10}, 3);
  check(x);
  check(x, w);
  check(x, Tensor(), b);
  check(x, w, b);
}

TEST(LayerNormOp, RowLengthsAroundWarpAndBlockSizes) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 10;
  for (const std::int64_t d : {1, 2, 31, 32, 33, 255, 256, 257, 768, 5000}) {
    check(ref::random_cuda({3, d}, seed), random_weight(d, seed + 1),
          ref::random_cuda({d}, seed + 2));
    seed += 3;
  }
}

TEST(LayerNormOp, OneDimensionalInput) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({17}, 40), random_weight(17, 41), ref::random_cuda({17}, 42));
}

TEST(LayerNormOp, NonContiguousInputAndParameters) {
  SKIP_IF_NO_CUDA();
  // The normalized dimension has stride != 1, the rows aren't evenly spaced.
  const Tensor x = ref::random_cuda({9, 6, 8}, 50).permute({1, 0, 2}).transpose(1, 2);  // [6, 8, 9]
  ASSERT_FALSE(x.is_contiguous());
  const Tensor w = random_weight(18, 51).slice(0, 0, 18, 2);  // stride 2
  const Tensor b = ref::random_cuda({1}, 52).expand({9});     // stride 0
  check(x, w, b);
  check(ref::random_cuda({1, 9}, 53).expand({5, 9}));  // every row is the same memory
}

TEST(LayerNormOp, ManyRows) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({70000, 3}, 60), random_weight(3, 61), ref::random_cuda({3}, 62));
}

TEST(LayerNormOp, LargeMeanDoesntCancel) {
  SKIP_IF_NO_CUDA();
  // E[x^2] - mean^2 (about 10001 - 10000) would be off by ~1e-3 here; the two-pass variance
  // isn't. The float32 sum of the row still shifts the mean by ~1e-5, hence atol 1e-4.
  check(ref::random_cuda({8, 256}, 70, [](float v) { return 100.0f + v; }), Tensor(), Tensor(),
        1e-5f, 1e-4);
}

TEST(LayerNormOp, OutputHasZeroMeanAndUnitVariance) {
  SKIP_IF_NO_CUDA();
  const Tensor y =
      fg::layer_norm(ref::random_cuda({5, 300}, 80, [](float v) { return 3.0f * v - 2.0f; }),
                     Tensor(), Tensor(), 0.0f);
  EXPECT_TRUE(ref::close(fg::mean(y, 1).to_vector(), std::vector<float>(5, 0.0f), 0.0, 1e-5));
  EXPECT_TRUE(ref::close(fg::mean(y * y, 1).to_vector(), std::vector<float>(5, 1.0f), 1e-4, 1e-5));
}

TEST(LayerNormOp, ConstantRowGivesBias) {
  SKIP_IF_NO_CUDA();
  // Variance 0: eps keeps 1 / sqrt(var + eps) finite and (x - mean) is exactly 0.
  const Tensor x = fg::full({2, 4}, 3.5, {.device = fg::Device::cuda()});
  const Tensor b = ref::random_cuda({4}, 90);
  const std::vector<float> bias = b.to_vector();
  const std::vector<float> out = fg::layer_norm(x, random_weight(4, 91), b).to_vector();
  EXPECT_TRUE(
      ref::close(out, {bias[0], bias[1], bias[2], bias[3], bias[0], bias[1], bias[2], bias[3]}));
}

TEST(LayerNormOp, EpsIsAddedToTheVariance) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({4, 16}, 100, [](float v) { return 0.01f * v; });
  check(x, Tensor(), Tensor(), 0.0f);
  check(x, Tensor(), Tensor(), 1e-3f);  // comparable to the variance, so it matters
}

TEST(LayerNormOp, NanPropagatesWithinItsRow) {
  SKIP_IF_NO_CUDA();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor x = fg::tensor({1.0f, nan, 2.0f, 1.0f, 2.0f, 3.0f}, {2, 3}, fg::Device::cuda());
  const std::vector<float> out = fg::layer_norm(x).to_vector();
  for (int i = 0; i < 3; ++i) EXPECT_TRUE(std::isnan(out[i]));
  for (int i = 3; i < 6; ++i) EXPECT_TRUE(std::isfinite(out[i]));
}

TEST(LayerNormOp, EmptyInput) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({0, 5}, 110), random_weight(5, 111), ref::random_cuda({5}, 112));
  check(ref::random_cuda({4, 0}, 113));
}

TEST(LayerNormOp, RejectsInvalidInputs) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  const Tensor x = fg::ones({2, 3}, gpu);
  EXPECT_THROW(fg::layer_norm(fg::ones({}, gpu)), fg::Error);                // no dimension
  EXPECT_THROW(fg::layer_norm(fg::ones({2, 3})), fg::Error);                 // CPU input
  EXPECT_THROW(fg::layer_norm(x, fg::ones({4}, gpu)), fg::Error);            // wrong weight size
  EXPECT_THROW(fg::layer_norm(x, fg::ones({1, 3}, gpu)), fg::Error);         // weight not 1-D
  EXPECT_THROW(fg::layer_norm(x, Tensor(), fg::ones({2}, gpu)), fg::Error);  // wrong bias size
  EXPECT_THROW(fg::layer_norm(x, fg::ones({3})), fg::Error);                 // weight on the CPU
  EXPECT_THROW(fg::layer_norm(x, Tensor(), Tensor(), -1.0f), fg::Error);     // negative eps
}

}  // namespace
