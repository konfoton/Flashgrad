#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "gradcheck.h"
#include "reference.h"

namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;
using gradcheck::Values;

void check_rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f,
                    const gradcheck::Options& options = {}) {
  const std::int64_t d = x.size(x.dim() - 1);
  const auto op = [eps](const std::vector<Tensor>& in) { return fg::rms_norm(in[0], in[1], eps); };
  const auto reference = [&](const std::vector<Values>& in) {
    return ref::rms_norm(in[0], in[1], d, eps);
  };
  EXPECT_TRUE(gradcheck::check(op, reference, {x, weight}, options))
      << fg::describe(x) << " with weight " << fg::describe(weight);
}

TEST(RmsNormGrads, Sizes) {
  SKIP_IF_NO_CUDA();
  check_rms_norm(ref::random_cuda({1, 1}, 1), ref::random_cuda({1}, 2));
  check_rms_norm(ref::random_cuda({3, 5}, 3), ref::random_cuda({5}, 4));
  check_rms_norm(ref::random_cuda({2, 3, 8}, 5), ref::random_cuda({8}, 6));
  check_rms_norm(ref::random_cuda({7}, 7), ref::random_cuda({7}, 8), 1e-2f);
}

TEST(RmsNormGrads, NonContiguousInput) {
  SKIP_IF_NO_CUDA();
  check_rms_norm(ref::random_cuda({6, 4}, 10).t(), ref::random_cuda({6}, 11));
}

TEST(RmsNormGrads, OnlyOneInputRequiresGrad) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({4, 6}, 20), w = ref::random_cuda({6}, 21);
  check_rms_norm(x, w, 1e-6f, {.requires_grad = {true, false}});
  check_rms_norm(x, w, 1e-6f, {.requires_grad = {false, true}});
}

}  // namespace
