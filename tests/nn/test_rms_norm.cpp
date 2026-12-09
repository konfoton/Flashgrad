#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/linear.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/nn/rms_norm.h"
#include "flashgrad/optim/adam.h"
#include "reference.h"

// nn::RMSNorm: the parameter (on the CPU), forward and training (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

TEST(RMSNorm, WeightStartsAtOnes) {
  const nn::RMSNorm norm(6);
  EXPECT_EQ(norm.dim(), 6);
  EXPECT_EQ(norm.eps(), 1e-6f);
  EXPECT_EQ(norm.weight().shape(), fg::Shape({6}));
  EXPECT_EQ(norm.weight().to_vector(), std::vector<float>(6, 1.0f));
  ASSERT_EQ(norm.named_parameters().size(), 1u);
  EXPECT_EQ(norm.named_parameters()[0].first, "weight");
  EXPECT_TRUE(norm.weight().requires_grad());
  EXPECT_TRUE(norm.weight().device().is_cpu());
}

TEST(RMSNorm, RejectsBadOptions) {
  EXPECT_THROW(nn::RMSNorm(0), fg::Error);
  EXPECT_THROW(nn::RMSNorm(-3), fg::Error);
  EXPECT_THROW(nn::RMSNorm(4, {.eps = -1.0f}), fg::Error);
}

TEST(RMSNorm, CreatesTheWeightOnTheRequestedDevice) {
  SKIP_IF_NO_CUDA();
  const nn::RMSNorm norm(4, {.device = fg::Device::cuda()});
  EXPECT_TRUE(norm.weight().device().is_cuda());
}

TEST(RMSNorm, ForwardMatchesTheReference) {
  SKIP_IF_NO_CUDA();
  nn::RMSNorm norm(48, {.eps = 1e-5f, .device = fg::Device::cuda()});
  {
    const fg::NoGradGuard no_grad;  // a weight that isn't all ones
    norm.weight().copy_(ref::random_cuda({48}, 1));
  }
  const Tensor x = ref::random_cuda({2, 5, 48}, 2);
  const Tensor out = norm(x);
  EXPECT_EQ(out.shape(), x.shape());
  EXPECT_TRUE(out.requires_grad());
  EXPECT_TRUE(ref::close(out.to_vector(),
                         ref::rms_norm(x.to_vector(), norm.weight().to_vector(), 48, 1e-5), 1e-5,
                         1e-5));
}

TEST(RMSNorm, RejectsTheWrongLastDimension) {
  SKIP_IF_NO_CUDA();
  nn::RMSNorm norm(8, {.device = fg::Device::cuda()});
  EXPECT_THROW(norm(ref::random_cuda({3, 7}, 3)), fg::Error);
  EXPECT_THROW(norm(fg::ones({}, {.device = fg::Device::cuda()})), fg::Error);
}

TEST(RMSNorm, WeightIsTrained) {
  SKIP_IF_NO_CUDA();
  // A norm followed by a linear layer fits a fixed target; the norm's weight must change.
  const fg::Device gpu = fg::Device::cuda();
  fg::manual_seed(3);
  auto norm = std::make_shared<nn::RMSNorm>(16, nn::RMSNormOptions{.device = gpu});
  auto fc = std::make_shared<nn::Linear>(16, 4, nn::LinearOptions{.device = gpu});
  const Tensor x = ref::random_cuda({32, 16}, 4);
  const Tensor y = ref::random_cuda({32, 4}, 5);
  std::vector<Tensor> params = norm->parameters();
  for (const Tensor& p : fc->parameters()) params.push_back(p);
  fg::optim::Adam adam(params, {.lr = 0.02f});
  float first_loss = 0.0f, loss_value = 0.0f;
  for (int step = 0; step < 200; ++step) {
    const Tensor diff = (*fc)((*norm)(x)) - y;
    const Tensor loss = fg::mean(diff * diff);
    adam.zero_grad();
    loss.backward();
    adam.step();
    loss_value = loss.item();
    if (step == 0) first_loss = loss_value;
  }
  EXPECT_LT(loss_value, 0.5f * first_loss);
  EXPECT_NE(norm->weight().to_vector(), std::vector<float>(16, 1.0f));
}

}  // namespace
