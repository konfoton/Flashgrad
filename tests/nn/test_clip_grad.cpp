#include "flashgrad/nn/clip_grad.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "reference.h"

// nn::clip_grad_norm_, against a host reference in double.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

// A CUDA leaf of the given shape whose gradient is `grad` (which may be non-contiguous).
Tensor with_grad(const Tensor& grad) {
  const Tensor p = fg::zeros(grad.shape(), {.device = fg::Device::cuda()}).requires_grad_();
  p.set_grad(grad);
  return p;
}

double norm_ref(const std::vector<std::vector<float>>& grads) {
  double squares = 0.0;
  for (const auto& g : grads) {
    for (const float v : g) squares += static_cast<double>(v) * v;
  }
  return std::sqrt(squares);
}

TEST(ClipGradNorm, RejectsInvalidArguments) {
  EXPECT_THROW(nn::clip_grad_norm_({}, 0.0f), fg::Error);
  EXPECT_THROW(nn::clip_grad_norm_({}, -1.0f), fg::Error);
  const Tensor cpu = fg::zeros({2}).requires_grad_();
  cpu.set_grad(fg::ones({2}));
  EXPECT_THROW(nn::clip_grad_norm_({cpu}, 1.0f), fg::Error);
}

TEST(ClipGradNorm, WithoutGradientsReturnsZero) {
  const Tensor p = fg::zeros({3}).requires_grad_();
  const Tensor total = nn::clip_grad_norm_({p}, 1.0f);
  EXPECT_EQ(total.dim(), 0);
  EXPECT_EQ(total.item(), 0.0f);
  EXPECT_EQ(nn::clip_grad_norm_({}, 1.0f).item(), 0.0f);
}

// Gradients of awkward sizes, including an empty one, a single element, one that isn't a
// multiple of the block size and a non-contiguous one.
std::vector<Tensor> awkward_parameters() {
  return {
      with_grad(ref::random_cuda({1000, 7}, 1)),  with_grad(ref::random_cuda({0}, 2)),
      with_grad(ref::random_cuda({1}, 3)),        with_grad(ref::random_cuda({257}, 4)),
      with_grad(ref::random_cuda({5, 3}, 5).t()),
  };
}

TEST(ClipGradNorm, ClipsToMaxNorm) {
  SKIP_IF_NO_CUDA();
  const std::vector<Tensor> params = awkward_parameters();
  std::vector<std::vector<float>> before;
  for (const Tensor& p : params) before.push_back(p.grad().to_vector());
  const double expected_total = norm_ref(before);
  ASSERT_GT(expected_total, 1.0);

  const Tensor total = nn::clip_grad_norm_(params, 1.0f);
  EXPECT_EQ(total.dim(), 0);
  EXPECT_TRUE(total.device().is_cuda());
  EXPECT_FALSE(total.requires_grad());
  EXPECT_NEAR(total.item(), expected_total, 1e-5 * expected_total);

  const double scale = 1.0 / (expected_total + 1e-6);
  std::vector<std::vector<float>> after;
  for (std::size_t i = 0; i < params.size(); ++i) {
    std::vector<float> expected;
    for (const float v : before[i]) expected.push_back(static_cast<float>(v * scale));
    after.push_back(params[i].grad().to_vector());
    EXPECT_TRUE(ref::close(after.back(), expected, 1e-5, 1e-7)) << "parameter " << i;
  }
  EXPECT_NEAR(norm_ref(after), 1.0, 1e-5);
}

TEST(ClipGradNorm, LeavesSmallGradientsUnchanged) {
  SKIP_IF_NO_CUDA();
  const std::vector<Tensor> params = awkward_parameters();
  std::vector<std::vector<float>> before;
  for (const Tensor& p : params) before.push_back(p.grad().to_vector());
  const double expected_total = norm_ref(before);

  const Tensor total = nn::clip_grad_norm_(params, static_cast<float>(2.0 * expected_total));
  EXPECT_NEAR(total.item(), expected_total, 1e-5 * expected_total);
  for (std::size_t i = 0; i < params.size(); ++i) {
    // The scale is exactly 1, so the values don't change at all.
    EXPECT_EQ(params[i].grad().to_vector(), before[i]) << "parameter " << i;
  }
}

TEST(ClipGradNorm, SkipsParametersWithoutAGradient) {
  SKIP_IF_NO_CUDA();
  const Tensor with = with_grad(fg::tensor({3.0f, 4.0f}, fg::Device::cuda()));  // norm 5
  const Tensor without = fg::ones({2}, {.device = fg::Device::cuda()}).requires_grad_();
  const Tensor total = nn::clip_grad_norm_({with, without}, 1.0f);
  EXPECT_NEAR(total.item(), 5.0f, 1e-5f);
  EXPECT_TRUE(ref::close(with.grad().to_vector(), {0.6f, 0.8f}, 1e-5, 1e-6));
  EXPECT_FALSE(without.grad().defined());
}

TEST(ClipGradNorm, ZeroGradientsStayZero) {
  SKIP_IF_NO_CUDA();
  const Tensor p = with_grad(fg::zeros({4}, {.device = fg::Device::cuda()}));
  const Tensor total = nn::clip_grad_norm_({p}, 1.0f);
  EXPECT_EQ(total.item(), 0.0f);
  EXPECT_EQ(p.grad().to_vector(), std::vector<float>(4, 0.0f));
}

TEST(ClipGradNorm, ClipsGradientsFromBackward) {
  SKIP_IF_NO_CUDA();
  // loss = sum(10 * w) gives grad 10 everywhere: norm 10 * sqrt(n).
  const Tensor w = fg::ones({16}, {.device = fg::Device::cuda()}).requires_grad_();
  fg::sum(w * 10.0f).backward();
  const Tensor total = nn::clip_grad_norm_({w}, 2.0f);
  EXPECT_NEAR(total.item(), 40.0f, 1e-4f);
  EXPECT_TRUE(ref::close(w.grad().to_vector(), std::vector<float>(16, 0.5f), 1e-5, 1e-6));
}

}  // namespace
