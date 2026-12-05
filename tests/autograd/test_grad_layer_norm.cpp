#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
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

// The float32 backward against float64 finite differences: the row statistics add a few
// rounding steps beyond an elementwise op, so the tolerances are a bit looser than the default.
const gradcheck::Options kTolerance{.rtol = 1e-3, .atol = 1e-4};

// Gradcheck of layer_norm(x, weight, bias); weight and bias may be undefined (not passed).
void check_layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias,
                      std::vector<bool> requires_grad = {}, float eps = 1e-5f) {
  const bool has_w = weight.defined(), has_b = bias.defined();
  std::vector<Tensor> inputs{x};
  if (has_w) inputs.push_back(weight);
  if (has_b) inputs.push_back(bias);
  const auto op = [&](const std::vector<Tensor>& in) {
    return fg::layer_norm(in[0], has_w ? in[1] : Tensor(), has_b ? in[has_w ? 2 : 1] : Tensor(),
                          eps);
  };
  const std::int64_t d = x.size(-1);
  const auto reference = [&](const std::vector<Values>& in) {
    return ref::layer_norm(in[0], d, has_w ? in[1] : Values{}, has_b ? in[has_w ? 2 : 1] : Values{},
                           eps);
  };
  gradcheck::Options options = kTolerance;
  options.requires_grad = std::move(requires_grad);
  EXPECT_TRUE(gradcheck::check(op, reference, inputs, options)) << fg::describe(x);
}

Tensor random_weight(std::int64_t d, std::uint64_t seed) {
  return ref::random_cuda({d}, seed, [](float v) { return 1.0f + 0.5f * v; });
}

TEST(LayerNormGrads, InputWeightAndBias) {
  SKIP_IF_NO_CUDA();
  check_layer_norm(ref::random_cuda({3, 4, 6}, 1), random_weight(6, 2), ref::random_cuda({6}, 3));
}

TEST(LayerNormGrads, WithoutAffineParameters) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({5, 7}, 10);
  check_layer_norm(x, Tensor(), Tensor());
  check_layer_norm(x, random_weight(7, 11), Tensor());
  check_layer_norm(x, Tensor(), ref::random_cuda({7}, 12));
}

TEST(LayerNormGrads, OnlySomeInputsRequireGrad) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({4, 5}, 20);
  const Tensor w = random_weight(5, 21);
  const Tensor b = ref::random_cuda({5}, 22);
  check_layer_norm(x, w, b, {false, true, true});  // parameters only, as in a frozen input
  check_layer_norm(x, w, b, {true, false, false});
  check_layer_norm(x, w, b, {false, false, true});
}

TEST(LayerNormGrads, RowLongerThanTheBlock) {
  SKIP_IF_NO_CUDA();
  // 300 > 256 threads: each thread handles more than one element per pass.
  check_layer_norm(ref::random_cuda({2, 300}, 30), random_weight(300, 31),
                   ref::random_cuda({300}, 32));
}

TEST(LayerNormGrads, MoreRowsThanParameterChunks) {
  SKIP_IF_NO_CUDA();
  // 300 rows > 128 chunks: some partial sums cover several rows before the final reduction.
  check_layer_norm(ref::random_cuda({300, 4}, 40), random_weight(4, 41), ref::random_cuda({4}, 42),
                   {false, true, true});
}

TEST(LayerNormGrads, NonContiguousInputAndWeight) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({6, 4}, 50).t();  // [4, 6], the normalized dim has stride 4
  check_layer_norm(x, random_weight(12, 51).slice(0, 0, 12, 2), ref::random_cuda({6}, 52));
}

TEST(LayerNormGrads, SingleFeature) {
  SKIP_IF_NO_CUDA();
  // d = 1: the output is exactly the bias, so x and weight get zero gradients.
  check_layer_norm(ref::random_cuda({3, 1}, 60), random_weight(1, 61), ref::random_cuda({1}, 62));
}

TEST(LayerNormGrads, EmptyBatchGivesZeroParameterGradients) {
  SKIP_IF_NO_CUDA();
  const Tensor x = ref::random_cuda({0, 3}, 70).requires_grad_();
  const Tensor w = random_weight(3, 71).requires_grad_();
  const Tensor b = ref::random_cuda({3}, 72).requires_grad_();
  fg::sum(fg::layer_norm(x, w, b)).backward();
  EXPECT_EQ(w.grad().to_vector(), std::vector<float>(3, 0.0f));
  EXPECT_EQ(b.grad().to_vector(), std::vector<float>(3, 0.0f));
}

}  // namespace
