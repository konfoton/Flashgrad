#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/conv.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/optim/adam.h"
#include "gradcheck.h"
#include "reference.h"

// nn::functional::conv2d and nn::Conv2d, against ref::conv2d.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
namespace F = flashgrad::nn::functional;
using fg::Tensor;
using gradcheck::Values;

struct Geometry {
  fg::Shape x;  // [B, C, H, W]
  std::int64_t out_channels;
  std::int64_t k;
  std::int64_t stride;
  std::int64_t padding;
};

fg::Shape weight_shape(const Geometry& g) { return {g.out_channels, g.x[1], g.k, g.k}; }

std::int64_t out_size(std::int64_t size, const Geometry& g) {
  return (size + 2 * g.padding - g.k) / g.stride + 1;
}

// Compares conv2d(x, weight, bias) with the reference; x may be any view of shape g.x.
void check_forward(const Tensor& x, const Tensor& weight, const Tensor& bias, const Geometry& g) {
  const Tensor out = F::conv2d(x, weight, bias, g.stride, g.padding);
  ASSERT_EQ(out.shape(),
            fg::Shape({g.x[0], g.out_channels, out_size(g.x[2], g), out_size(g.x[3], g)}));
  EXPECT_TRUE(out.is_contiguous());
  const std::vector<float> b = bias.defined() ? bias.to_vector() : std::vector<float>();
  EXPECT_TRUE(ref::close(
      out.to_vector(),
      ref::conv2d(x.to_vector(), g.x, weight.to_vector(), weight_shape(g), b, g.stride, g.padding),
      1e-4, 1e-4))
      << fg::describe(x) << " with " << fg::describe(weight) << ", stride " << g.stride
      << ", padding " << g.padding;
}

const std::vector<Geometry> kGeometries = {
    {{1, 1, 5, 5}, 1, 3, 1, 0},    {{2, 3, 6, 6}, 4, 3, 1, 1},  // "same" padding
    {{2, 2, 7, 6}, 3, 3, 2, 1},                                 // stride 2, H != W
    {{1, 4, 8, 8}, 2, 5, 2, 2},    {{3, 5, 4, 4}, 6, 1, 1, 0},  // 1x1: a matmul over the channels
    {{2, 2, 9, 9}, 3, 2, 3, 0},                                 // gaps between the windows
    {{1, 1, 3, 3}, 2, 5, 1, 2},                                 // kernel larger than the image
    {{4, 16, 12, 12}, 8, 3, 1, 1},
};

// ---- functional::conv2d -----------------------------------------------------------------

TEST(Conv2dFunctional, MatchesReference) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 1;
  for (const Geometry& g : kGeometries) {
    check_forward(ref::random_cuda(g.x, seed), ref::random_cuda(weight_shape(g), seed + 100),
                  ref::random_cuda({g.out_channels}, seed + 200), g);
    ++seed;
  }
}

TEST(Conv2dFunctional, WithoutBias) {
  SKIP_IF_NO_CUDA();
  const Geometry g{{2, 3, 6, 6}, 4, 3, 1, 1};
  check_forward(ref::random_cuda(g.x, 10), ref::random_cuda(weight_shape(g), 11), Tensor(), g);
}

TEST(Conv2dFunctional, NonContiguousInput) {
  SKIP_IF_NO_CUDA();
  const Geometry g{{2, 3, 6, 5}, 4, 3, 1, 1};
  // Channels-last storage [B, H, W, C] seen as [B, C, H, W].
  check_forward(ref::random_cuda({2, 6, 5, 3}, 20).permute({0, 3, 1, 2}),
                ref::random_cuda(weight_shape(g), 21), ref::random_cuda({4}, 22), g);
}

TEST(Conv2dFunctional, GradientsOfInputWeightAndBias) {
  SKIP_IF_NO_CUDA();
  const std::vector<Geometry> geometries = {{{2, 2, 5, 5}, 3, 3, 1, 1}, {{1, 2, 7, 6}, 2, 3, 2, 1}};
  for (const Geometry& g : geometries) {
    const fg::Shape xs = g.x, ws = weight_shape(g);
    const auto op = [g](const std::vector<Tensor>& in) {
      return F::conv2d(in[0], in[1], in[2], g.stride, g.padding);
    };
    const auto reference = [&](const std::vector<Values>& in) {
      return ref::conv2d(in[0], xs, in[1], ws, in[2], g.stride, g.padding);
    };
    EXPECT_TRUE(gradcheck::check(op, reference,
                                 {ref::random_cuda(xs, 30), ref::random_cuda(ws, 31),
                                  ref::random_cuda({g.out_channels}, 32)}))
        << "stride " << g.stride << ", padding " << g.padding;
  }
}

TEST(Conv2dFunctional, RejectsInvalidShapes) {
  // The shapes are checked before anything runs on the GPU, so CPU tensors are enough here.
  const Tensor x = fg::zeros({1, 2, 5, 5});
  const Tensor w = fg::zeros({3, 2, 3, 3});
  const Tensor b = fg::zeros({3});
  EXPECT_THROW(F::conv2d(fg::zeros({2, 5, 5}), w, b), fg::Error);     // x not 4-D
  EXPECT_THROW(F::conv2d(x, fg::zeros({3, 2, 3}), b), fg::Error);     // weight not 4-D
  EXPECT_THROW(F::conv2d(x, fg::zeros({3, 2, 3, 2}), b), fg::Error);  // not square
  EXPECT_THROW(F::conv2d(x, fg::zeros({3, 4, 3, 3}), b), fg::Error);  // channels differ
  EXPECT_THROW(F::conv2d(x, w, fg::zeros({4})), fg::Error);           // bias size
  EXPECT_THROW(F::conv2d(x, w, fg::zeros({3, 1})), fg::Error);        // bias not 1-D
}

// ---- nn::Conv2d -------------------------------------------------------------------------

std::vector<std::string> names(const nn::Module& module) {
  std::vector<std::string> out;
  for (const auto& [name, tensor] : module.named_parameters()) out.push_back(name);
  return out;
}

TEST(Conv2d, ParameterShapesAndNames) {
  const nn::Conv2d conv(3, 8, 5, {.stride = 2, .padding = 1});
  EXPECT_EQ(conv.in_channels(), 3);
  EXPECT_EQ(conv.out_channels(), 8);
  EXPECT_EQ(conv.kernel_size(), 5);
  EXPECT_EQ(conv.stride(), 2);
  EXPECT_EQ(conv.padding(), 1);
  EXPECT_EQ(conv.weight().shape(), fg::Shape({8, 3, 5, 5}));
  EXPECT_EQ(conv.bias().shape(), fg::Shape({8}));
  EXPECT_EQ(names(conv), (std::vector<std::string>{"weight", "bias"}));
  EXPECT_TRUE(conv.weight().requires_grad());
  EXPECT_TRUE(conv.weight().device().is_cpu());
}

TEST(Conv2d, WithoutBias) {
  const nn::Conv2d conv(3, 8, 3, {.bias = false});
  EXPECT_FALSE(conv.bias().defined());
  EXPECT_EQ(names(conv), (std::vector<std::string>{"weight"}));
}

TEST(Conv2d, InitializationIsUniformOnPlusMinusOneOverSqrtFanIn) {
  fg::manual_seed(1);
  const nn::Conv2d conv(4, 64, 3);
  const double k = 1.0 / std::sqrt(4.0 * 3 * 3);
  for (const Tensor& t : {conv.weight(), conv.bias()}) {
    const std::vector<float> values = t.to_vector();
    double sum = 0.0, sum_sq = 0.0;
    for (const float v : values) {
      EXPECT_GE(v, -k);
      EXPECT_LE(v, k);
      sum += v;
      sum_sq += static_cast<double>(v) * v;
    }
    const double n = static_cast<double>(values.size());
    const double mean = sum / n;
    EXPECT_NEAR(mean, 0.0, 0.3 * k);
    EXPECT_NEAR(std::sqrt(sum_sq / n - mean * mean), k / std::sqrt(3.0), 0.2 * k);
  }
}

TEST(Conv2d, RejectsInvalidSizes) {
  EXPECT_THROW(nn::Conv2d(0, 4, 3), fg::Error);
  EXPECT_THROW(nn::Conv2d(3, 0, 3), fg::Error);
  EXPECT_THROW(nn::Conv2d(3, 4, 0), fg::Error);
  EXPECT_THROW(nn::Conv2d(3, 4, 3, {.stride = 0}), fg::Error);
  EXPECT_THROW(nn::Conv2d(3, 4, 3, {.padding = -1}), fg::Error);
}

TEST(Conv2d, CreatesParametersOnTheRequestedDevice) {
  SKIP_IF_NO_CUDA();
  const nn::Conv2d conv(3, 4, 3, {.device = fg::Device::cuda()});
  EXPECT_TRUE(conv.weight().device().is_cuda());
  EXPECT_TRUE(conv.bias().device().is_cuda());
}

TEST(Conv2d, ForwardMatchesFunctional) {
  SKIP_IF_NO_CUDA();
  nn::Conv2d conv(3, 4, 3, {.stride = 2, .padding = 1, .device = fg::Device::cuda()});
  const Tensor x = ref::random_cuda({2, 3, 7, 7}, 40);
  EXPECT_EQ(conv(x).to_vector(), F::conv2d(x, conv.weight(), conv.bias(), 2, 1).to_vector());
}

TEST(Conv2d, LearnsAKnownFilter) {
  SKIP_IF_NO_CUDA();
  // The target is the output of a fixed random convolution; a fresh layer trained with Adam
  // should reproduce it.
  const fg::Device gpu = fg::Device::cuda();
  fg::manual_seed(3);
  const Tensor x = ref::random_cuda({8, 2, 8, 8}, 50);
  const Tensor target =
      F::conv2d(x, ref::random_cuda({3, 2, 3, 3}, 51), ref::random_cuda({3}, 52), 1, 1);
  nn::Conv2d conv(2, 3, 3, {.padding = 1, .device = gpu});
  fg::optim::Adam adam(conv.parameters(), {.lr = 0.05f});
  float first_loss = 0.0f, loss_value = 0.0f;
  for (int step = 0; step < 300; ++step) {
    const Tensor loss = nn::mse_loss(conv(x), target);
    loss_value = loss.item();
    if (step == 0) first_loss = loss_value;
    adam.zero_grad();
    loss.backward();
    adam.step();
  }
  EXPECT_LT(loss_value, 0.01f * first_loss);
}

}  // namespace
