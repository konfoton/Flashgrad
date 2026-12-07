#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/layer_norm.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/optim/adam.h"
#include "reference.h"

// nn::LayerNorm: parameters (on the CPU), forward and training (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

// ---- Construction ---------------------------------------------------------------------

TEST(LayerNorm, ParametersStartAsOnesAndZeros) {
  const nn::LayerNorm ln(5);
  EXPECT_EQ(ln.normalized_shape(), 5);
  EXPECT_EQ(ln.eps(), 1e-5f);
  const auto named = ln.named_parameters();
  ASSERT_EQ(named.size(), 2u);
  EXPECT_EQ(named[0].first, "weight");
  EXPECT_EQ(named[1].first, "bias");
  EXPECT_EQ(ln.weight().to_vector(), std::vector<float>(5, 1.0f));
  EXPECT_EQ(ln.bias().to_vector(), std::vector<float>(5, 0.0f));
  EXPECT_TRUE(ln.weight().requires_grad());
  EXPECT_TRUE(ln.bias().requires_grad());
  EXPECT_TRUE(ln.weight().device().is_cpu());
}

TEST(LayerNorm, WithoutBias) {
  const nn::LayerNorm ln(4, {.bias = false});
  ASSERT_EQ(ln.parameters().size(), 1u);
  EXPECT_TRUE(ln.weight().defined());
  EXPECT_FALSE(ln.bias().defined());
}

TEST(LayerNorm, WithoutElementwiseAffine) {
  const nn::LayerNorm ln(4, {.elementwise_affine = false});
  EXPECT_TRUE(ln.parameters().empty());
  EXPECT_FALSE(ln.weight().defined());
  EXPECT_FALSE(ln.bias().defined());
}

TEST(LayerNorm, RejectsBadOptions) {
  EXPECT_THROW(nn::LayerNorm(0), fg::Error);
  EXPECT_THROW(nn::LayerNorm(-3), fg::Error);
  EXPECT_THROW(nn::LayerNorm(4, {.eps = -1e-5f}), fg::Error);
}

TEST(LayerNorm, CreatesParametersOnTheRequestedDevice) {
  SKIP_IF_NO_CUDA();
  const nn::LayerNorm ln(3, {.device = fg::Device::cuda()});
  EXPECT_TRUE(ln.weight().device().is_cuda());
  EXPECT_TRUE(ln.bias().device().is_cuda());
}

// ---- Forward and training -------------------------------------------------------------

TEST(LayerNorm, ForwardNormalizesTheLastDimension) {
  SKIP_IF_NO_CUDA();
  nn::LayerNorm ln(8, {.device = fg::Device::cuda()});
  const Tensor x = ref::random_cuda({2, 3, 8}, 1);
  const Tensor y = ln(x);
  EXPECT_EQ(y.shape(), x.shape());
  EXPECT_TRUE(y.requires_grad());
  EXPECT_TRUE(
      ref::close(y.to_vector(), ref::layer_norm(x.to_vector(), 8, {}, {}, 1e-5), 1e-4, 1e-5));
}

TEST(LayerNorm, ForwardRejectsWrongInputShapes) {
  SKIP_IF_NO_CUDA();
  nn::LayerNorm ln(8, {.device = fg::Device::cuda()});
  EXPECT_THROW(ln(ref::random_cuda({2, 7}, 2)), fg::Error);
  EXPECT_THROW(ln(fg::ones({}, {.device = fg::Device::cuda()})), fg::Error);
}

TEST(LayerNorm, LearnsAScaleAndShift) {
  SKIP_IF_NO_CUDA();
  // Targets are normalized inputs times 2 plus 1; weight and bias must learn those values.
  const fg::Device gpu = fg::Device::cuda();
  auto ln = std::make_shared<nn::LayerNorm>(6, nn::LayerNormOptions{.device = gpu});
  const Tensor x = ref::random_cuda({64, 6}, 3);
  const Tensor target = fg::layer_norm(x) * 2.0f + 1.0f;
  fg::optim::Adam adam(ln->parameters(), {.lr = 0.05f});
  float loss_value = 0.0f;
  for (int step = 0; step < 300; ++step) {
    const Tensor loss = nn::mse_loss((*ln)(x), target);
    loss_value = loss.item();
    adam.zero_grad();
    loss.backward();
    adam.step();
  }
  EXPECT_LT(loss_value, 1e-4f);
  EXPECT_TRUE(ref::close(ln->weight().to_vector(), std::vector<float>(6, 2.0f), 0.0, 0.02));
  EXPECT_TRUE(ref::close(ln->bias().to_vector(), std::vector<float>(6, 1.0f), 0.0, 0.02));
}

}  // namespace
