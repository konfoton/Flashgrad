#include <gtest/gtest.h>

#include <cstdint>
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

void check(const Tensor& x, const Tensor& weight, float eps = 1e-6f) {
  const Tensor out = fg::rms_norm(x, weight, eps);
  EXPECT_EQ(out.shape(), x.shape());
  EXPECT_TRUE(out.device().is_cuda());
  EXPECT_TRUE(out.is_contiguous());
  const std::vector<float> expected =
      ref::rms_norm(x.to_vector(), weight.to_vector(), x.size(x.dim() - 1), eps);
  EXPECT_TRUE(ref::close(out.to_vector(), expected, 1e-5, 1e-5))
      << fg::describe(x) << " with weight " << fg::describe(weight);
}

TEST(RmsNormOps, RowLengths) {
  SKIP_IF_NO_CUDA();
  // Around the float4 width, the warp size, the switch from a warp per row to a block per row
  // (1024) and the block of 16 warps (512 threads).
  std::uint64_t seed = 1;
  for (const std::int64_t d :
       {1, 2, 3, 4, 5, 31, 32, 33, 100, 511, 512, 513, 1000, 1023, 1024, 1025, 1028, 2051, 4096}) {
    for (const std::int64_t rows : {1, 3, 64}) {
      check(ref::random_cuda({rows, d}, seed), ref::random_cuda({d}, seed + 1));
      seed += 2;
    }
  }
}

TEST(RmsNormOps, SingleVectorAndBatches) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({4096}, 10), ref::random_cuda({4096}, 11));  // a single vector
  check(ref::random_cuda({2, 7, 96}, 12), ref::random_cuda({96}, 13));  // [B, S, C]
  check(ref::random_cuda({2, 3, 5, 10}, 14), ref::random_cuda({10}, 15));
  check(ref::random_cuda({5000, 8}, 16), ref::random_cuda({8}, 17));  // many short rows
}

TEST(RmsNormOps, NonContiguousAndMisalignedInputs) {
  SKIP_IF_NO_CUDA();
  // Offset by one float: rows that aren't 16-byte aligned (scalar loads), for both kernels.
  check(ref::random_cuda({6, 65}, 20).slice(1, 1), ref::random_cuda({64}, 21));
  check(ref::random_cuda({3, 2049}, 26).slice(1, 1), ref::random_cuda({2048}, 27));
  // Aligned rows but a misaligned weight (the warp kernel also loads weight as float4).
  check(ref::random_cuda({6, 64}, 28), ref::random_cuda({65}, 29).slice(0, 1));
  // Transposed and strided inputs and weight.
  check(ref::random_cuda({48, 5}, 22).t(), ref::random_cuda({96}, 23).slice(0, 0, 96, 2));
  // Expanded rows (stride 0).
  check(ref::random_cuda({1, 40}, 24).expand({9, 40}), ref::random_cuda({40}, 25));
}

TEST(RmsNormOps, EpsAndZeroRows) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  check(ref::random_cuda({4, 16}, 30), ref::random_cuda({16}, 31), 1e-2f);
  // A row of zeros stays zero (0 * 1/sqrt(eps)), and the other rows aren't affected.
  const Tensor x = fg::zeros({3, 20}, gpu);
  x.select(0, 1).copy_(ref::random_cuda({20}, 32));
  check(x, ref::random_cuda({20}, 33), 1e-5f);
}

TEST(RmsNormOps, ScaleInvariantPerRow) {
  SKIP_IF_NO_CUDA();
  // rms_norm(c * x) == rms_norm(x) for c > 0 (with eps negligible).
  const Tensor x = ref::random_cuda({5, 300}, 40), w = ref::random_cuda({300}, 41);
  EXPECT_TRUE(ref::close(fg::rms_norm(x * 1000.0f, w, 0.0f).to_vector(),
                         fg::rms_norm(x, w, 0.0f).to_vector(), 1e-5, 1e-5));
}

TEST(RmsNormOps, EmptyTensors) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_EQ(fg::rms_norm(fg::empty({0, 8}, gpu), fg::ones({8}, gpu)).shape(),
            (fg::Shape{0, 8}));
  EXPECT_EQ(fg::rms_norm(fg::empty({3, 0}, gpu), fg::empty({0}, gpu)).shape(),
            (fg::Shape{3, 0}));
}

TEST(RmsNormOps, RejectsInvalidInputs) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_THROW(fg::rms_norm(fg::ones({2, 3}, gpu), fg::ones({4}, gpu)), fg::Error);
  EXPECT_THROW(fg::rms_norm(fg::ones({2, 3}, gpu), fg::ones({1, 3}, gpu)), fg::Error);
  EXPECT_THROW(fg::rms_norm(fg::ones({}, gpu), fg::ones({1}, gpu)), fg::Error);
  EXPECT_THROW(fg::rms_norm(fg::ones({2, 3}, gpu), fg::ones({3}, gpu), -1.0f), fg::Error);
  EXPECT_THROW(fg::rms_norm(fg::ones({2, 3}), fg::ones({3})), fg::Error);  // CPU tensors
  EXPECT_THROW(fg::rms_norm(fg::ones({2, 3}, gpu), fg::ones({3})), fg::Error);
}

// Runs backward through rms_norm with a random output gradient and compares grad_x and grad_w
// with the double-precision reference. grad_w sums over all rows, so its tolerance grows
// with the row count.
void check_backward(const Tensor& x_in, const Tensor& w_in, bool need_x = true,
                    bool need_w = true, float eps = 1e-6f) {
  const Tensor x = x_in.detach(), w = w_in.detach();
  if (need_x) x.requires_grad_();
  if (need_w) w.requires_grad_();
  const Tensor g = ref::random_cuda(x.shape(), 999);
  fg::rms_norm(x, w, eps).backward(g);
  const std::int64_t d = x.size(x.dim() - 1);
  const auto [grad_x, grad_w] =
      ref::rms_norm_backward(x.to_vector(), w.to_vector(), g.to_vector(), d, eps);
  if (need_x) {
    EXPECT_EQ(x.grad().shape(), x.shape());
    EXPECT_TRUE(ref::close(x.grad().to_vector(), grad_x, 1e-4, 1e-4)) << fg::describe(x);
  }
  if (need_w) {
    const double rows = d == 0 ? 0.0 : static_cast<double>(x.numel() / d);
    EXPECT_EQ(w.grad().shape(), w.shape());
    EXPECT_TRUE(ref::close(w.grad().to_vector(), grad_w, 1e-4, 1e-5 * (rows + 1)))
        << fg::describe(x);
  }
}

TEST(RmsNormBackward, RowLengths) {
  SKIP_IF_NO_CUDA();
  // Both kernels (warp per row up to 1024, block per row above) and their scalar tails.
  std::uint64_t seed = 100;
  for (const std::int64_t d : {1, 3, 4, 33, 100, 512, 1023, 1024, 1025, 2051, 4096}) {
    check_backward(ref::random_cuda({5, d}, seed), ref::random_cuda({d}, seed + 1));
    seed += 2;
  }
}

TEST(RmsNormBackward, WeightGradAcrossChunks) {
  SKIP_IF_NO_CUDA();
  // 64 rows: one chunk, written straight into grad_w; 200 and 1000 rows: summed over chunks.
  check_backward(ref::random_cuda({64, 70}, 110), ref::random_cuda({70}, 111));
  check_backward(ref::random_cuda({200, 300}, 112), ref::random_cuda({300}, 113));
  check_backward(ref::random_cuda({2, 500, 1100}, 114), ref::random_cuda({1100}, 115));
  // More rows than 65535 chunks of 64: the chunks grow instead.
  check_backward(ref::random_cuda({4200000, 1}, 116), ref::random_cuda({1}, 117), false, true);
}

TEST(RmsNormBackward, OnlyOneGradient) {
  SKIP_IF_NO_CUDA();
  for (const std::int64_t d : {96, 2048}) {
    check_backward(ref::random_cuda({7, d}, 120), ref::random_cuda({d}, 121), true, false);
    check_backward(ref::random_cuda({7, d}, 122), ref::random_cuda({d}, 123), false, true);
  }
}

TEST(RmsNormBackward, MisalignedAndStridedInputs) {
  SKIP_IF_NO_CUDA();
  check_backward(ref::random_cuda({6, 65}, 130).slice(1, 1), ref::random_cuda({64}, 131));
  check_backward(ref::random_cuda({3, 2049}, 132).slice(1, 1), ref::random_cuda({2048}, 133));
  check_backward(ref::random_cuda({6, 64}, 134), ref::random_cuda({65}, 135).slice(0, 1));
  check_backward(ref::random_cuda({40, 9}, 136).t(), ref::random_cuda({40}, 137));
}

TEST(RmsNormBackward, EmptyRows) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  const Tensor x = fg::empty({0, 8}, gpu).requires_grad_();
  const Tensor w = fg::ones({8}, gpu).requires_grad_();
  fg::rms_norm(x, w).backward(fg::empty({0, 8}, gpu));
  EXPECT_EQ(x.grad().shape(), x.shape());
  EXPECT_EQ(w.grad().to_vector(), std::vector<float>(8, 0.0f));
}

}  // namespace
