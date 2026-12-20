#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "reference.h"

// scaled_dot_product_attention, forward (gradients: autograd/test_grad_attention.cpp).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;

// Compares with the reference; q [..., L, D], k and v [..., S, D].
void check_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
  const Tensor out = fg::scaled_dot_product_attention(q, k, v, causal);
  EXPECT_EQ(out.shape(), q.shape());
  EXPECT_TRUE(out.is_contiguous());
  std::int64_t matrices = 1;
  for (std::int64_t i = 0; i + 2 < q.dim(); ++i) matrices *= q.size(i);
  const ref::AttentionSize size{matrices, q.size(-2), k.size(-2), q.size(-1), causal};
  EXPECT_TRUE(ref::close(out.to_vector(),
                         ref::attention(q.to_vector(), k.to_vector(), v.to_vector(), size), 1e-4,
                         1e-5))
      << fg::describe(q) << ", " << fg::describe(k) << ", causal " << causal;
}

struct Size {
  std::int64_t b, h, l, s, d;
};

// D = 32 and 64 with L = S run the FlashAttention kernels, with lengths around the tile size (32);
// the other sizes are composed of matmul and softmax.
TEST(Attention, Sizes) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 1;
  for (const Size n :
       {Size{1, 1, 1, 1, 1}, Size{2, 3, 5, 5, 4}, Size{1, 2, 31, 31, 7}, Size{2, 2, 32, 32, 16},
        Size{2, 2, 33, 33, 17}, Size{3, 1, 64, 64, 32}, Size{1, 2, 70, 70, 48},
        Size{2, 3, 100, 100, 64}, Size{1, 2, 40, 40, 65}, Size{2, 2, 37, 37, 128},
        Size{1, 2, 16, 16, 100}, Size{1, 1, 300, 300, 8}, Size{1, 2, 35, 3, 12},
        Size{1, 2, 3, 70, 12}, Size{1, 2, 50, 20, 96}, Size{1, 2, 20, 50, 96},
        Size{2, 2, 9, 9, 130}, Size{1, 1, 1, 1, 32}, Size{2, 3, 5, 5, 64},
        Size{2, 2, 31, 31, 64}, Size{2, 2, 32, 32, 32}, Size{2, 2, 33, 33, 64},
        Size{1, 2, 65, 65, 32}, Size{1, 2, 300, 300, 64}, Size{1, 2, 5, 8, 200}}) {
    const Tensor q = ref::random_cuda({n.b, n.h, n.l, n.d}, seed++);
    const Tensor k = ref::random_cuda({n.b, n.h, n.s, n.d}, seed++);
    const Tensor v = ref::random_cuda({n.b, n.h, n.s, n.d}, seed++);
    check_attention(q, k, v, false);
    check_attention(q, k, v, true);
  }
}

TEST(Attention, LeadingDims) {
  SKIP_IF_NO_CUDA();
  for (const fg::Shape& lead : {fg::Shape{}, fg::Shape{3}, fg::Shape{2, 1, 3}}) {
    fg::Shape shape = lead;
    shape.insert(shape.end(), {34, 32});
    const Tensor q = ref::random_cuda(shape, 1), k = ref::random_cuda(shape, 2);
    check_attention(q, k, ref::random_cuda(shape, 3), true);
  }
}

// Heads split from one [B, T, 3 * H * D] tensor with views, as in CausalSelfAttention.
TEST(Attention, SplitHeadViews) {
  SKIP_IF_NO_CUDA();
  constexpr std::int64_t kB = 2, kT = 35, kH = 3;
  for (const std::int64_t d : {6, 32, 64}) {
    const Tensor qkv = ref::random_cuda({kB, kT, 3 * kH * d}, 4);
    const auto heads = [&](std::int64_t i) {
      return qkv.slice(2, i * kH * d, (i + 1) * kH * d).view({kB, kT, kH, d}).transpose(1, 2);
    };
    check_attention(heads(0), heads(1), heads(2), true);
  }
}

TEST(Attention, OtherStridedInputs) {
  SKIP_IF_NO_CUDA();
  for (const std::int64_t d : {8, 32}) {
    // Rows that aren't contiguous, an unaligned offset, every other row, an expanded batch.
    const Tensor q = ref::random_cuda({2, 3, d, 34}, 5).transpose(2, 3);
    const Tensor k = ref::random_cuda({2, 3, 34, d + 1}, 6).slice(3, 1, d + 1);
    const Tensor v = ref::random_cuda({2, 3, 68, d}, 7).slice(2, 0, 68, 2);
    check_attention(q, k, v, false);
    check_attention(q, k, ref::random_cuda({1, 3, 34, d}, 8).expand({2, 3, 34, d}), true);
    // Contiguous, but not aligned to float4.
    const Tensor x = ref::random_cuda({2 * 34 * d + 1}, 9).slice(0, 1).view({2, 34, d});
    check_attention(x, x, x, true);
  }
  check_attention(ref::random_cuda({2, 1, 34}, 9).transpose(1, 2),
                  ref::random_cuda({2, 34, 1}, 10), ref::random_cuda({2, 34, 1}, 11), true);
}

TEST(Attention, EmptyInputs) {
  SKIP_IF_NO_CUDA();
  for (const std::int64_t d : {8, 32}) {
    const Tensor none = ref::random_cuda({2, 2, 0, d}, 1);
    const Tensor some = ref::random_cuda({2, 2, 5, d}, 2);
    const Tensor no_batch = ref::random_cuda({0, 2, 5, d}, 3);
    EXPECT_EQ(fg::scaled_dot_product_attention(none, some, some).shape(), none.shape());
    EXPECT_EQ(fg::scaled_dot_product_attention(no_batch, no_batch, no_batch).shape(),
              no_batch.shape());
    // Nothing to attend to: a sum over no values.
    EXPECT_EQ(fg::scaled_dot_product_attention(some, none, none).to_vector(),
              std::vector<float>(static_cast<std::size_t>(2 * 2 * 5 * d), 0.0f));
  }
}

TEST(Attention, LargeScoresDontOverflow) {
  SKIP_IF_NO_CUDA();
  // Scores in the hundreds, growing from tile to tile and shrinking.
  const auto scale = [](float x) { return 30.0f * x; };
  const Tensor q = ref::random_cuda({1, 2, 70, 32}, 1, scale);
  const Tensor k = ref::random_cuda({1, 2, 70, 32}, 2, scale);
  const Tensor v = ref::random_cuda({1, 2, 70, 32}, 3);
  const std::vector<float> expected =
      ref::attention(q.to_vector(), k.to_vector(), v.to_vector(), {2, 70, 70, 32, true});
  EXPECT_TRUE(ref::close(fg::scaled_dot_product_attention(q, k, v, true).to_vector(), expected,
                         1e-3, 1e-3));
}

TEST(Attention, NanStaysInItsRowAndDoesNotLeakIntoLaterCalls) {
  SKIP_IF_NO_CUDA();
  constexpr std::int64_t kT = 40, kD = 32;
  const fg::Device gpu = fg::Device::cuda();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor q = ref::random_cuda({64, 8, kT, kD}, 1), k = ref::random_cuda({64, 8, kT, kD}, 2);
  const std::vector<float> clean = fg::scaled_dot_product_attention(q, k, k, true).to_vector();

  std::vector<float> values = q.to_vector();
  values[static_cast<std::size_t>(3 * kD + 1)] = nan;  // query 3 of the first head
  const Tensor q_nan = fg::tensor(values, q.shape(), gpu);
  const std::vector<float> out = fg::scaled_dot_product_attention(q_nan, k, k, true).to_vector();
  std::vector<float> expected = clean;
  for (std::int64_t c = 0; c < kD; ++c) expected[static_cast<std::size_t>(3 * kD + c)] = nan;
  EXPECT_TRUE(ref::close(out, expected));

  // Shared memory isn't cleared between blocks: fill it with NaN, then compute again.
  const Tensor all_nan = fg::full(q.shape(), nan, {.device = gpu});
  fg::scaled_dot_product_attention(all_nan, all_nan, all_nan);
  EXPECT_TRUE(ref::close(fg::scaled_dot_product_attention(q, k, k, true).to_vector(), clean));
}

TEST(Attention, RejectsBadInputs) {
  SKIP_IF_NO_CUDA();
  const auto t = [](const fg::Shape& shape) { return ref::random_cuda(shape, 1); };
  const auto attention = [](const Tensor& q, const Tensor& k, const Tensor& v) {
    return fg::scaled_dot_product_attention(q, k, v);
  };
  const Tensor x = t({2, 3, 4});
  EXPECT_THROW(attention(Tensor(), x, x), fg::Error);
  EXPECT_THROW(attention(x.cpu(), x, x), fg::Error);
  EXPECT_THROW(attention(t({4}), t({4}), t({4})), fg::Error);
  EXPECT_THROW(attention(x, t({2, 3, 5}), t({2, 3, 5})), fg::Error);  // head dim
  EXPECT_THROW(attention(x, t({1, 3, 4}), t({1, 3, 4})), fg::Error);  // batch
  EXPECT_THROW(attention(x, x, t({2, 5, 4})), fg::Error);             // S of key and value
  EXPECT_THROW(attention(x, t({3, 4}), t({3, 4})), fg::Error);        // number of dims
  EXPECT_THROW(attention(t({2, 3, 0}), t({2, 3, 0}), t({2, 3, 0})), fg::Error);
}

}  // namespace
