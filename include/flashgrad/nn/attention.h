#pragma once

#include <cstdint>
#include <memory>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/linear.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

struct CausalSelfAttentionOptions {
  Device device = Device::cpu();  // where the parameters and the mask are created
  // true: scaled_dot_product_attention (FlashAttention kernels). false: the same attention
  // composed of matmul, the mask and softmax, which stores the [T, T] scores of every head.
  bool flash = true;
};

// Multi-head causal self-attention, as in GPT-2. For x [B, T, embed_dim] with T <= block_size:
//
//   q, k, v = split(qkv(x))                    each [B, num_heads, T, head_dim]
//   att     = softmax(q @ k^T / sqrt(head_dim) + mask[:T, :T])
//   y       = proj(merge_heads(att @ v))       [B, T, embed_dim]
//
// with head_dim = embed_dim / num_heads. mask [block_size, block_size] holds 0 where position j
// may be seen from position i (j <= i) and -inf where it may not (j > i), so no position looks
// at the future. It is a constant built once in the constructor, not a parameter. With
// options.flash the kernels compute att @ v directly and apply the mask themselves.
//
//   auto attn = std::make_shared<CausalSelfAttention>(
//       64, 4, 256, CausalSelfAttentionOptions{.device = Device::cuda()});
//   Tensor y = (*attn)(x);   // x [8, 100, 64] -> y [8, 100, 64]
class CausalSelfAttention : public Module {
 public:
  // embed_dim, num_heads and block_size must be positive and embed_dim divisible by num_heads.
  CausalSelfAttention(std::int64_t embed_dim, std::int64_t num_heads, std::int64_t block_size,
                      CausalSelfAttentionOptions options = {});

  Tensor forward(const Tensor& x) override;

  std::int64_t embed_dim() const { return embed_dim_; }
  std::int64_t num_heads() const { return num_heads_; }
  std::int64_t head_dim() const { return embed_dim_ / num_heads_; }
  std::int64_t block_size() const { return block_size_; }
  bool flash() const { return flash_; }
  const Tensor& mask() const { return mask_; }

 private:
  std::int64_t embed_dim_;
  std::int64_t num_heads_;
  std::int64_t block_size_;
  bool flash_;
  std::shared_ptr<Linear> qkv_;   // embed_dim -> 3 * embed_dim: q, k and v of every head
  std::shared_ptr<Linear> proj_;  // embed_dim -> embed_dim, after the heads are merged
  Tensor mask_;                   // [block_size, block_size], 0 or -inf
};

}  // namespace flashgrad::nn
