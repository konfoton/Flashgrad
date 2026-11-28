#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/embedding.h"
#include "flashgrad/nn/linear.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/optim/adam.h"
#include "reference.h"

// nn::Embedding: parameter shape and initialization (on the CPU), forward and training (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

// ---- Construction ---------------------------------------------------------------------

TEST(Embedding, ParameterShapeAndName) {
  const nn::Embedding emb(10, 4);
  EXPECT_EQ(emb.num_embeddings(), 10);
  EXPECT_EQ(emb.embedding_dim(), 4);
  EXPECT_EQ(emb.weight().shape(), fg::Shape({10, 4}));
  ASSERT_EQ(emb.named_parameters().size(), 1u);
  EXPECT_EQ(emb.named_parameters()[0].first, "weight");
  EXPECT_TRUE(emb.weight().requires_grad());
  EXPECT_TRUE(emb.weight().device().is_cpu());
}

// Mean and standard deviation of the weight's values.
std::pair<double, double> moments(const Tensor& t) {
  const std::vector<float> values = t.to_vector();
  double sum = 0.0, sum_sq = 0.0;
  for (const float v : values) {
    sum += v;
    sum_sq += static_cast<double>(v) * v;
  }
  const double n = static_cast<double>(values.size());
  const double mean = sum / n;
  return {mean, std::sqrt(sum_sq / n - mean * mean)};
}

TEST(Embedding, InitializationIsStandardNormal) {
  fg::manual_seed(1);
  const auto [mean, std_dev] = moments(nn::Embedding(200, 100).weight());
  EXPECT_NEAR(mean, 0.0, 0.02);
  EXPECT_NEAR(std_dev, 1.0, 0.02);
}

TEST(Embedding, InitStdScalesTheWeight) {
  fg::manual_seed(2);
  const auto [mean, std_dev] = moments(nn::Embedding(200, 100, {.init_std = 0.02f}).weight());
  EXPECT_NEAR(mean, 0.0, 0.0004);
  EXPECT_NEAR(std_dev, 0.02, 0.0004);
}

TEST(Embedding, ManualSeedMakesInitializationReproducible) {
  fg::manual_seed(42);
  const nn::Embedding a(5, 6);
  fg::manual_seed(42);
  const nn::Embedding b(5, 6);
  const nn::Embedding c(5, 6);
  EXPECT_EQ(a.weight().to_vector(), b.weight().to_vector());
  EXPECT_NE(a.weight().to_vector(), c.weight().to_vector());
}

TEST(Embedding, RejectsBadOptions) {
  EXPECT_THROW(nn::Embedding(0, 4), fg::Error);
  EXPECT_THROW(nn::Embedding(3, 0), fg::Error);
  EXPECT_THROW(nn::Embedding(-1, 4), fg::Error);
  EXPECT_THROW(nn::Embedding(3, 4, {.init_std = -1.0f}), fg::Error);
}

TEST(Embedding, CreatesTheWeightOnTheRequestedDevice) {
  SKIP_IF_NO_CUDA();
  const nn::Embedding emb(3, 4, {.device = fg::Device::cuda()});
  EXPECT_TRUE(emb.weight().device().is_cuda());
}

// ---- Forward and training -------------------------------------------------------------

TEST(Embedding, ForwardLooksUpRows) {
  SKIP_IF_NO_CUDA();
  nn::Embedding emb(7, 5, {.device = fg::Device::cuda()});
  const Tensor ids = fg::tensor({6, 0, 3, 3, 1, 6}, {2, 3}, fg::Device::cuda());
  const Tensor out = emb(ids);
  EXPECT_EQ(out.shape(), fg::Shape({2, 3, 5}));
  EXPECT_TRUE(out.requires_grad());
  EXPECT_TRUE(ref::close(out.to_vector(),
                         ref::embedding(emb.weight().to_vector(), 7, 5, ids.to_vector()), 0.0,
                         0.0));
}

TEST(Embedding, TokenPlusPositionEmbeddingsLikeGpt) {
  SKIP_IF_NO_CUDA();
  // x = tok(ids) + pos(arange(seq)): [batch, seq, dim] + [seq, dim] broadcasts.
  const fg::Device gpu = fg::Device::cuda();
  nn::Embedding tok(11, 4, {.device = gpu});
  nn::Embedding pos(3, 4, {.device = gpu});
  const Tensor ids = fg::tensor({1, 2, 3, 10, 9, 1}, {2, 3}, gpu);
  const Tensor x = tok(ids) + pos(fg::arange(3.0, {.device = gpu}));
  EXPECT_EQ(x.shape(), fg::Shape({2, 3, 4}));
  fg::sum(x).backward();
  // Every position is used once per sequence; token 1 is used twice.
  EXPECT_TRUE(ref::close(pos.weight().grad().to_vector(), std::vector<float>(12, 2.0f), 0.0, 0.0));
  const std::vector<float> tok_grad = tok.weight().grad().to_vector();
  EXPECT_EQ(tok_grad[1 * 4], 2.0f);
  EXPECT_EQ(tok_grad[0 * 4], 0.0f);
}

TEST(Embedding, LearnsToClassifyTokens) {
  SKIP_IF_NO_CUDA();
  // Each of 20 tokens belongs to class token % 3; embedding + linear must learn the mapping.
  const fg::Device gpu = fg::Device::cuda();
  fg::manual_seed(5);
  auto emb = std::make_shared<nn::Embedding>(20, 8, nn::EmbeddingOptions{.device = gpu});
  auto fc = std::make_shared<nn::Linear>(8, 3, nn::LinearOptions{.device = gpu});
  std::vector<float> ids, labels;
  for (int i = 0; i < 20; ++i) {
    ids.push_back(static_cast<float>(i));
    labels.push_back(static_cast<float>(i % 3));
  }
  const Tensor x = fg::tensor(ids, gpu);
  const Tensor y = fg::tensor(labels, gpu);
  std::vector<Tensor> params = emb->parameters();
  for (const Tensor& p : fc->parameters()) params.push_back(p);
  fg::optim::Adam adam(params, {.lr = 0.05f});
  float loss_value = 0.0f;
  for (int step = 0; step < 200; ++step) {
    const Tensor loss = nn::cross_entropy((*fc)((*emb)(x)), y);
    loss_value = loss.item();
    adam.zero_grad();
    loss.backward();
    adam.step();
  }
  EXPECT_LT(loss_value, 0.01f);
}

}  // namespace
