#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/gpt.h"
#include "flashgrad/nn/loss.h"
#include "reference.h"

// nn::GPT: construction and initialization (on the CPU), forward and gradients (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

nn::GPTConfig tiny_config() {
  return {.vocab_size = 11, .block_size = 6, .embed_dim = 8, .num_heads = 2, .num_layers = 3};
}

Tensor parameter(const nn::Module& module, const std::string& name) {
  for (const auto& [n, p] : module.named_parameters()) {
    if (n == name) return p;
  }
  ADD_FAILURE() << "no parameter " << name;
  return Tensor();
}

double max_abs(const Tensor& t) {
  double m = 0.0;
  for (const float v : t.to_vector()) m = std::max(m, std::abs(static_cast<double>(v)));
  return m;
}

TEST(GPT, ParametersAndShapes) {
  const nn::GPT gpt(tiny_config());
  // 2 embeddings + 3 blocks of 12 + ln_f (2); weight tying: no separate output weight.
  EXPECT_EQ(gpt.parameters().size(), 2u + 3u * 12u + 2u);
  EXPECT_EQ(parameter(gpt, "tok_emb.weight").shape(), fg::Shape({11, 8}));
  EXPECT_EQ(parameter(gpt, "pos_emb.weight").shape(), fg::Shape({6, 8}));
  EXPECT_EQ(parameter(gpt, "blocks.2.mlp.fc.weight").shape(), fg::Shape({8, 32}));
  EXPECT_EQ(parameter(gpt, "ln_f.weight").shape(), fg::Shape({8}));
}

TEST(GPT, RejectsBadSizes) {
  nn::GPTConfig config = tiny_config();
  config.num_layers = 0;
  EXPECT_THROW(nn::GPT{config}, fg::Error);
  config = tiny_config();
  config.num_heads = 3;  // 8 % 3 != 0
  EXPECT_THROW(nn::GPT{config}, fg::Error);
}

TEST(GPT, ResidualOutputProjectionsAreScaledDown) {
  fg::manual_seed(1);
  const nn::GPT gpt(tiny_config());
  // Linear starts uniform on [-k, k] with k = 1 / sqrt(in); the residual outputs are then
  // scaled by 1 / sqrt(2 N) with N = 3.
  const double scale = 1.0 / std::sqrt(6.0);
  EXPECT_LE(max_abs(parameter(gpt, "blocks.0.attn.proj.weight")), scale / std::sqrt(8.0));
  EXPECT_LE(max_abs(parameter(gpt, "blocks.1.mlp.proj.weight")), scale / std::sqrt(32.0));
  // The other projections keep the default range, so some of their weights exceed it.
  EXPECT_GT(max_abs(parameter(gpt, "blocks.0.attn.qkv.weight")), scale / std::sqrt(8.0));
}

TEST(GPT, EmbeddingsStartSmall) {
  fg::manual_seed(2);
  const nn::GPT gpt({.vocab_size = 200, .block_size = 64, .embed_dim = 32, .num_heads = 4,
                     .num_layers = 1});
  for (const char* name : {"tok_emb.weight", "pos_emb.weight"}) {
    const std::vector<float> v = parameter(gpt, name).to_vector();
    double sum_sq = 0.0;
    for (const float x : v) sum_sq += static_cast<double>(x) * x;
    EXPECT_NEAR(std::sqrt(sum_sq / static_cast<double>(v.size())), 0.02, 0.002) << name;
  }
}

// ---- Forward --------------------------------------------------------------------------

// Token indices [batch, seq] in 0 .. vocab - 1, as floats on the GPU.
Tensor random_indices(std::int64_t batch, std::int64_t seq, std::int64_t vocab,
                      std::uint64_t seed) {
  fg::Generator gen(seed);
  std::vector<float> values = fg::rand({batch, seq}, {}, &gen).to_vector();
  for (float& v : values) v = std::floor(v * static_cast<float>(vocab));
  return fg::tensor(values, {batch, seq}, fg::Device::cuda());
}

nn::GPTConfig tiny_cuda_config() {
  nn::GPTConfig config = tiny_config();
  config.device = fg::Device::cuda();
  return config;
}

TEST(GPT, ForwardShapes) {
  SKIP_IF_NO_CUDA();
  nn::GPT gpt(tiny_cuda_config());
  for (const std::int64_t t : {1, 4, 6}) {
    EXPECT_EQ(gpt(random_indices(2, t, 11, 1)).shape(), fg::Shape({2, t, 11})) << "T " << t;
  }
}

TEST(GPT, ForwardRejectsWrongInputs) {
  SKIP_IF_NO_CUDA();
  nn::GPT gpt(tiny_cuda_config());
  EXPECT_THROW(gpt(random_indices(2, 7, 11, 2)), fg::Error);  // T > block_size
  EXPECT_THROW(gpt(fg::zeros({6}, {.device = fg::Device::cuda()})), fg::Error);  // 1-D
}

TEST(GPT, InitialLossIsAboutLogVocab) {
  SKIP_IF_NO_CUDA();
  // Small embeddings and the tied output projection give logits near 0, so the predicted
  // distribution is nearly uniform: cross-entropy ~ ln(V).
  fg::manual_seed(3);
  nn::GPT gpt(tiny_cuda_config());
  const Tensor indices = random_indices(4, 6, 11, 3);
  const Tensor targets = random_indices(4, 6, 11, 4);
  const Tensor loss = nn::cross_entropy(gpt(indices).view({24, 11}), targets.view({24}));
  EXPECT_NEAR(loss.item(), std::log(11.0), 0.05);
}

TEST(GPT, ChangingATokenDoesNotChangeEarlierLogits) {
  SKIP_IF_NO_CUDA();
  constexpr std::int64_t kT = 6, kV = 11, kChanged = 3;
  nn::GPT gpt(tiny_cuda_config());
  const Tensor indices = random_indices(1, kT, kV, 5);
  std::vector<float> changed = indices.to_vector();
  changed[kChanged] = std::fmod(changed[kChanged] + 1.0f, static_cast<float>(kV));
  const std::vector<float> y = gpt(indices).to_vector();
  const std::vector<float> y_changed =
      gpt(fg::tensor(changed, {1, kT}, fg::Device::cuda())).to_vector();
  const auto row = [&](const std::vector<float>& v, std::int64_t t) {
    return std::vector<float>(v.begin() + t * kV, v.begin() + (t + 1) * kV);
  };
  for (std::int64_t t = 0; t < kChanged; ++t) {
    EXPECT_TRUE(ref::close(row(y_changed, t), row(y, t), 1e-6, 1e-6)) << "position " << t;
  }
  EXPECT_FALSE(ref::close(row(y_changed, kChanged), row(y, kChanged), 1e-4, 1e-4));
}

TEST(GPT, BothAttentionPathsGiveTheSameLogitsAndGradients) {
  SKIP_IF_NO_CUDA();
  nn::GPTConfig config{.vocab_size = 11, .block_size = 40, .embed_dim = 64, .num_heads = 2,
                       .num_layers = 2, .device = fg::Device::cuda()};
  std::vector<float> tokens(2 * 40);
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<float>(i * 7 % 11);
  const Tensor indices = fg::tensor(tokens, {2, 40}, fg::Device::cuda());
  std::vector<std::vector<float>> results[2];  // the logits, then every gradient
  for (const bool flash : {false, true}) {
    config.flash = flash;
    fg::manual_seed(3);
    nn::GPT gpt(config);
    const Tensor logits = gpt(indices);
    logits.backward(ref::random_cuda(logits.shape(), 4));
    results[flash].push_back(logits.to_vector());
    for (const auto& [name, param] : gpt.named_parameters()) {
      results[flash].push_back(param.grad().to_vector());
    }
  }
  ASSERT_EQ(results[0].size(), results[1].size());
  for (std::size_t i = 0; i < results[0].size(); ++i) {
    EXPECT_TRUE(ref::close(results[1][i], results[0][i], 1e-3, 1e-4)) << "result " << i;
  }
}

TEST(GPT, EveryParameterGetsAGradient) {
  SKIP_IF_NO_CUDA();
  nn::GPT gpt(tiny_cuda_config());
  const Tensor loss = nn::cross_entropy(gpt(random_indices(2, 6, 11, 6)).view({12, 11}),
                                        random_indices(2, 6, 11, 7).view({12}));
  loss.backward();
  for (const auto& [name, param] : gpt.named_parameters()) {
    ASSERT_TRUE(param.grad().defined()) << name;
    EXPECT_EQ(param.grad().shape(), param.shape()) << name;
  }
}

}  // namespace
