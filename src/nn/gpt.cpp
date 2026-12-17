#include "flashgrad/nn/gpt.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/nn/transformer.h"

namespace flashgrad::nn {

namespace {

constexpr float kEmbeddingInitStd = 0.02f;

// Multiplies the parameter `p` by `factor` in place, through the host so it works on any
// device.
void scale_parameter(const Tensor& p, float factor) {
  std::vector<float> values = p.to_vector();
  for (float& v : values) v *= factor;
  const NoGradGuard no_grad;
  p.copy_(tensor(values, p.shape()));
}

}  // namespace

GPT::GPT(GPTConfig config) : config_(config) {
  FG_CHECK(config.vocab_size > 0 && config.block_size > 0 && config.embed_dim > 0 &&
               config.num_heads > 0 && config.num_layers > 0,
           "GPT: sizes must be positive, got vocab_size ", config.vocab_size, ", block_size ",
           config.block_size, ", embed_dim ", config.embed_dim, ", num_heads ", config.num_heads,
           ", num_layers ", config.num_layers);
  const EmbeddingOptions embedding_options{.init_std = kEmbeddingInitStd, .device = config.device};
  tok_emb_ = std::make_shared<Embedding>(config.vocab_size, config.embed_dim, embedding_options);
  pos_emb_ = std::make_shared<Embedding>(config.block_size, config.embed_dim, embedding_options);
  blocks_ = std::make_shared<Sequential>();
  for (std::int64_t i = 0; i < config.num_layers; ++i) {
    blocks_->push_back(std::make_shared<Block>(config.embed_dim, config.num_heads,
                                               config.block_size,
                                               BlockOptions{.device = config.device}));
  }
  ln_f_ = std::make_shared<LayerNorm>(config.embed_dim, LayerNormOptions{.device = config.device});
  register_module("tok_emb", tok_emb_);
  register_module("pos_emb", pos_emb_);
  register_module("blocks", blocks_);
  register_module("ln_f", ln_f_);

  const float residual_scale = 1.0f / std::sqrt(2.0f * static_cast<float>(config.num_layers));
  for (const auto& [name, param] : named_parameters()) {
    if (name.ends_with("attn.proj.weight") || name.ends_with("mlp.proj.weight")) {
      scale_parameter(param, residual_scale);
    }
  }
}

Tensor GPT::forward(const Tensor& indices) {
  FG_CHECK(indices.dim() == 2, "GPT: expected token indices [B, T], got ", describe(indices));
  FG_CHECK(indices.size(1) <= config_.block_size, "GPT: sequence length ", indices.size(1),
           " exceeds block_size ", config_.block_size);
  // Positions 0 .. T-1: arange(static_cast<double>(T), {.device = indices.device()}).
  const Tensor x = (*tok_emb_)(indices) + (*pos_emb_)(arange(static_cast<double>(indices.size(1)),
                                                             {.device = indices.device()}));
  return matmul((*ln_f_)((*blocks_)(x)), (*tok_emb_).weight().transpose(0, 1));
}

}  // namespace flashgrad::nn
