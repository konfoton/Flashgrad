#include <gtest/gtest.h>

#include <cstddef>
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

// Finite differences; for small inputs.
void gradcheck_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal,
                         const std::vector<bool>& requires_grad = {}) {
  std::int64_t matrices = 1;
  for (std::int64_t i = 0; i + 2 < q.dim(); ++i) matrices *= q.size(i);
  const ref::AttentionSize size{matrices, q.size(-2), k.size(-2), q.size(-1), causal};
  const auto op = [causal](const std::vector<Tensor>& in) {
    return fg::scaled_dot_product_attention(in[0], in[1], in[2], causal);
  };
  const auto reference = [&](const std::vector<Values>& in) {
    return ref::attention(in[0], in[1], in[2], size);
  };
  EXPECT_TRUE(gradcheck::check(op, reference, {q, k, v}, {.requires_grad = requires_grad}))
      << fg::describe(q) << ", " << fg::describe(k) << ", causal " << causal;
}

TEST(AttentionGrads, FiniteDifferences) {
  SKIP_IF_NO_CUDA();
  for (const bool causal : {false, true}) {
    gradcheck_attention(ref::random_cuda({1, 1, 1, 1}, 1), ref::random_cuda({1, 1, 1, 1}, 2),
                        ref::random_cuda({1, 1, 1, 1}, 3), causal);
    gradcheck_attention(ref::random_cuda({2, 2, 5, 4}, 4), ref::random_cuda({2, 2, 5, 4}, 5),
                        ref::random_cuda({2, 2, 5, 4}, 6), causal);
    gradcheck_attention(ref::random_cuda({3, 7}, 7), ref::random_cuda({6, 7}, 8),
                        ref::random_cuda({6, 7}, 9), causal);
    gradcheck_attention(ref::random_cuda({2, 34, 2}, 10), ref::random_cuda({2, 33, 2}, 11),
                        ref::random_cuda({2, 33, 2}, 12), causal);
    gradcheck_attention(ref::random_cuda({2, 3, 32}, 13), ref::random_cuda({2, 3, 32}, 14),
                        ref::random_cuda({2, 3, 32}, 15), causal);  // the kernels (D = 32, 64)
  }
}

TEST(AttentionGrads, NonContiguousInputs) {
  SKIP_IF_NO_CUDA();
  gradcheck_attention(ref::random_cuda({2, 5, 2, 32}, 1).transpose(1, 2),
                      ref::random_cuda({2, 2, 32, 5}, 2).transpose(2, 3),
                      ref::random_cuda({2, 2, 5, 33}, 3).slice(3, 1, 33), true);
}

TEST(AttentionGrads, SomeInputsRequireGrad) {
  SKIP_IF_NO_CUDA();
  const Tensor q = ref::random_cuda({2, 3, 32}, 1), k = ref::random_cuda({2, 3, 32}, 2),
               v = ref::random_cuda({2, 3, 32}, 3);
  gradcheck_attention(q, k, v, true, {true, false, false});
  gradcheck_attention(q, k, v, true, {false, true, false});
  gradcheck_attention(q, k, v, true, {false, false, true});
}

// One and several tiles for the kernels (D = 32, 64), and composed sizes; against the
// analytic reference, since finite differences would take too long.
TEST(AttentionGrads, TilesMatchReference) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 1;
  for (const ref::AttentionSize n :
       {ref::AttentionSize{4, 32, 32, 16}, ref::AttentionSize{2, 1, 1, 32},
        ref::AttentionSize{4, 32, 32, 64}, ref::AttentionSize{2, 65, 65, 64},
        ref::AttentionSize{2, 300, 300, 32}, ref::AttentionSize{4, 33, 33, 32},
        ref::AttentionSize{2, 100, 100, 64}, ref::AttentionSize{2, 70, 70, 40},
        ref::AttentionSize{2, 50, 50, 128}, ref::AttentionSize{2, 35, 35, 99},
        ref::AttentionSize{2, 300, 300, 8}, ref::AttentionSize{2, 20, 90, 24},
        ref::AttentionSize{2, 90, 20, 24}, ref::AttentionSize{2, 20, 50, 80},
        ref::AttentionSize{2, 50, 20, 80}}) {
    for (const bool causal : {false, true}) {
      ref::AttentionSize size = n;
      size.causal = causal;
      const std::int64_t heads = n.matrices / 2;
      const Tensor q = ref::random_cuda({2, heads, n.l, n.d}, seed++).requires_grad_();
      const Tensor k = ref::random_cuda({2, heads, n.s, n.d}, seed++).requires_grad_();
      const Tensor v = ref::random_cuda({2, heads, n.s, n.d}, seed++).requires_grad_();
      const Tensor g = ref::random_cuda({2, heads, n.l, n.d}, seed++);
      fg::scaled_dot_product_attention(q, k, v, causal).backward(g);
      const ref::AttentionGrads expected =
          ref::attention_backward(q.to_vector(), k.to_vector(), v.to_vector(), g.to_vector(), size);
      const auto name = [&] { return fg::describe(q) + ", " + fg::describe(k); };
      EXPECT_TRUE(ref::close(q.grad().to_vector(), expected.q, 1e-4, 2e-5)) << name() << causal;
      EXPECT_TRUE(ref::close(k.grad().to_vector(), expected.k, 1e-4, 2e-5)) << name() << causal;
      EXPECT_TRUE(ref::close(v.grad().to_vector(), expected.v, 1e-4, 2e-5)) << name() << causal;
    }
  }
}

TEST(AttentionGrads, SelfAttentionSumsTheGradientsOfItsRoles) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({2, 40, 32}, 1).requires_grad_();
  const Tensor g = ref::random_cuda({2, 40, 32}, 2);
  fg::scaled_dot_product_attention(x, x, x, true).backward(g);
  const std::vector<float> xv = x.to_vector();
  const ref::AttentionGrads parts =
      ref::attention_backward(xv, xv, xv, g.to_vector(), {2, 40, 40, 32, true});
  std::vector<float> expected = parts.q;
  for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += parts.k[i] + parts.v[i];
  EXPECT_TRUE(ref::close(x.grad().to_vector(), expected, 1e-4, 2e-5));
}

TEST(AttentionGrads, NoKeysGiveZeroGradients) {
  SKIP_IF_NO_CUDA();
  const Tensor q = ref::random_cuda({2, 3, 4}, 1).requires_grad_();
  const Tensor k = ref::random_cuda({2, 0, 4}, 2).requires_grad_();
  fg::scaled_dot_product_attention(q, k, k).backward(ref::random_cuda({2, 3, 4}, 3));
  EXPECT_EQ(q.grad().to_vector(), std::vector<float>(24, 0.0f));
  EXPECT_EQ(k.grad().shape(), k.shape());
}

}  // namespace
