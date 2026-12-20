#pragma once

#include <cstdint>
#include <memory>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/attention.h"
#include "flashgrad/nn/layer_norm.h"
#include "flashgrad/nn/linear.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

struct FeedForwardOptions {
  Device device = Device::cpu();  // where the parameters are created
};

// The feed-forward part (the "MLP") of a GPT-2 block, applied to every token independently.
// Named FeedForward because nn::MLP is the multilayer perceptron of sequential.h:
//
//   y = proj(gelu(fc(x)))      fc: embed_dim -> 4 * embed_dim, proj: 4 * embed_dim -> embed_dim
//
// x [..., embed_dim] -> y [..., embed_dim]; gelu is the tanh approximation (functional::gelu).
class FeedForward : public Module {
 public:
  // embed_dim must be positive.
  explicit FeedForward(std::int64_t embed_dim, FeedForwardOptions options = {});

  Tensor forward(const Tensor& x) override;

  std::int64_t embed_dim() const { return embed_dim_; }

 private:
  std::int64_t embed_dim_;
  std::shared_ptr<Linear> fc_;    // embed_dim -> 4 * embed_dim
  std::shared_ptr<Linear> proj_;  // 4 * embed_dim -> embed_dim
};

struct BlockOptions {
  Device device = Device::cpu();  // where the parameters and the mask are created
  bool flash = true;              // see CausalSelfAttentionOptions
};

// One pre-norm transformer block of GPT-2, for x [B, T, embed_dim] with T <= block_size:
//
//   x = x + attn(ln1(x))
//   x = x + mlp(ln2(x))
//
// The residual stream x is read through LayerNorm and written by addition.
class Block : public Module {
 public:
  // embed_dim, num_heads and block_size must be positive and embed_dim divisible by num_heads
  // (checked by CausalSelfAttention).
  Block(std::int64_t embed_dim, std::int64_t num_heads, std::int64_t block_size,
        BlockOptions options = {});

  Tensor forward(const Tensor& x) override;

 private:
  std::shared_ptr<LayerNorm> ln1_;
  std::shared_ptr<CausalSelfAttention> attn_;
  std::shared_ptr<LayerNorm> ln2_;
  std::shared_ptr<FeedForward> mlp_;
};

}  // namespace flashgrad::nn
