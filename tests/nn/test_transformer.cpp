#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/attention.h"
#include "flashgrad/nn/layer_norm.h"
#include "flashgrad/nn/transformer.h"
#include "gradcheck.h"
#include "reference.h"

// nn::FeedForward and nn::Block: construction (on the CPU), forward and gradients (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;
using gradcheck::Values;

std::vector<std::string> names(const nn::Module& module) {
  std::vector<std::string> out;
  for (const auto& [name, tensor] : module.named_parameters()) out.push_back(name);
  return out;
}

// ---- Construction ---------------------------------------------------------------------

TEST(FeedForward, ParametersAndShapes) {
  const nn::FeedForward mlp(8);
  EXPECT_EQ(mlp.embed_dim(), 8);
  EXPECT_EQ(names(mlp),
            (std::vector<std::string>{"fc.weight", "fc.bias", "proj.weight", "proj.bias"}));
  const auto params = mlp.parameters();
  EXPECT_EQ(params[0].shape(), fg::Shape({8, 32}));
  EXPECT_EQ(params[2].shape(), fg::Shape({32, 8}));
}

TEST(FeedForward, RejectsNonPositiveSize) { EXPECT_THROW(nn::FeedForward(0), fg::Error); }

TEST(Block, ParameterNames) {
  const nn::Block block(8, 2, 5);
  EXPECT_EQ(names(block),
            (std::vector<std::string>{"ln1.weight", "ln1.bias", "attn.qkv.weight",
                                      "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
                                      "ln2.weight", "ln2.bias", "mlp.fc.weight", "mlp.fc.bias",
                                      "mlp.proj.weight", "mlp.proj.bias"}));
}

TEST(Block, RejectsBadSizes) {
  EXPECT_THROW(nn::Block(8, 3, 5), fg::Error);  // 8 % 3 != 0
  EXPECT_THROW(nn::Block(8, 2, 0), fg::Error);
}

// ---- FeedForward ----------------------------------------------------------------------

double gelu_ref(double x) {
  const double k = std::sqrt(2.0 / std::numbers::pi);
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}

// rows [n, in] @ w [in, out] + b [out] on the host.
Values affine_ref(const Values& rows, const Values& w, const Values& b, std::int64_t n,
                  std::int64_t in, std::int64_t out) {
  const auto at = [](std::int64_t i) { return static_cast<std::size_t>(i); };
  Values y(at(n * out));
  for (std::int64_t r = 0; r < n; ++r) {
    for (std::int64_t o = 0; o < out; ++o) {
      double total = b[at(o)];
      for (std::int64_t i = 0; i < in; ++i) total += rows[at(r * in + i)] * w[at(i * out + o)];
      y[at(r * out + o)] = total;
    }
  }
  return y;
}

// proj(gelu(fc(x))) for x with n rows of c features, with the parameters of `mlp`.
Values feed_forward_ref(const Values& x, std::int64_t n, std::int64_t c,
                        const nn::FeedForward& mlp) {
  const auto p = mlp.parameters();
  Values h = affine_ref(x, gradcheck::to_values(p[0]), gradcheck::to_values(p[1]), n, c, 4 * c);
  for (double& v : h) v = gelu_ref(v);
  return affine_ref(h, gradcheck::to_values(p[2]), gradcheck::to_values(p[3]), n, 4 * c, c);
}

TEST(FeedForward, ForwardMatchesReference) {
  SKIP_IF_NO_CUDA();
  fg::manual_seed(1);
  nn::FeedForward mlp(8, {.device = fg::Device::cuda()});
  const Tensor x = ref::random_cuda({2, 3, 8}, 2);
  const Tensor y = mlp(x);
  EXPECT_EQ(y.shape(), fg::Shape({2, 3, 8}));
  const Values expected = feed_forward_ref(gradcheck::to_values(x), 6, 8, mlp);
  EXPECT_TRUE(ref::close(y.to_vector(), std::vector<float>(expected.begin(), expected.end()),
                         1e-4, 1e-5));
}

TEST(FeedForward, InputGradientMatchesFiniteDifferences) {
  SKIP_IF_NO_CUDA();
  fg::manual_seed(3);
  nn::FeedForward mlp(4, {.device = fg::Device::cuda()});
  const auto op = [&](const std::vector<Tensor>& in) { return mlp(in[0]); };
  const auto reference = [&](const std::vector<Values>& in) {
    return feed_forward_ref(in[0], 6, 4, mlp);
  };
  gradcheck::Options options;
  options.rtol = 1e-3;
  options.atol = 1e-4;
  EXPECT_TRUE(gradcheck::check(op, reference, {ref::random_cuda({2, 3, 4}, 4)}, options));
}

// ---- Block ----------------------------------------------------------------------------

TEST(Block, MatchesItsPartsComposedByHand) {
  SKIP_IF_NO_CUDA();
  // The same seed and construction order give the parts the same parameters as the block.
  const fg::Device gpu = fg::Device::cuda();
  fg::manual_seed(5);
  nn::Block block(8, 2, 6, {.device = gpu});
  fg::manual_seed(5);
  nn::LayerNorm ln1(8, {.device = gpu});
  nn::CausalSelfAttention attn(8, 2, 6, {.device = gpu});
  nn::LayerNorm ln2(8, {.device = gpu});
  nn::FeedForward mlp(8, {.device = gpu});

  const Tensor x = ref::random_cuda({2, 5, 8}, 6);
  const Tensor h = x + attn(ln1(x));
  const Tensor expected = h + mlp(ln2(h));
  EXPECT_TRUE(ref::close(block(x).to_vector(), expected.to_vector(), 1e-6, 1e-6));
}

TEST(Block, ChangingATokenDoesNotChangeEarlierOutputs) {
  SKIP_IF_NO_CUDA();
  constexpr std::int64_t kT = 6, kC = 8, kChanged = 3;
  const fg::Device gpu = fg::Device::cuda();
  nn::Block block(kC, 2, kT, {.device = gpu});
  const Tensor x = ref::random_cuda({1, kT, kC}, 7);
  // A different change per feature: LayerNorm would erase a constant shift of the whole token
  // (it subtracts the mean), and the block would then see no change at all.
  std::vector<float> changed = x.to_vector();
  for (std::int64_t f = 0; f < kC; ++f) {
    changed[static_cast<std::size_t>(kChanged * kC + f)] += static_cast<float>(f);
  }
  const std::vector<float> y = block(x).to_vector();
  const std::vector<float> y_changed = block(fg::tensor(changed, {1, kT, kC}, gpu)).to_vector();
  const auto row = [&](const std::vector<float>& v, std::int64_t t) {
    return std::vector<float>(v.begin() + t * kC, v.begin() + (t + 1) * kC);
  };
  for (std::int64_t t = 0; t < kChanged; ++t) {
    EXPECT_TRUE(ref::close(row(y_changed, t), row(y, t), 1e-6, 1e-6)) << "position " << t;
  }
  for (std::int64_t t = kChanged; t < kT; ++t) {
    EXPECT_FALSE(ref::close(row(y_changed, t), row(y, t), 1e-3, 1e-3)) << "position " << t;
  }
}

TEST(Block, EveryParameterGetsAGradient) {
  SKIP_IF_NO_CUDA();
  nn::Block block(8, 2, 6, {.device = fg::Device::cuda()});
  fg::sum(block(ref::random_cuda({2, 5, 8}, 8))).backward();
  for (const auto& [name, param] : block.named_parameters()) {
    ASSERT_TRUE(param.grad().defined()) << name;
    EXPECT_EQ(param.grad().shape(), param.shape()) << name;
  }
}

}  // namespace
