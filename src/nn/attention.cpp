#include "flashgrad/nn/attention.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/nn/functional.h"

namespace flashgrad::nn {

namespace F = functional;

namespace {

// The causal mask [size, size] on `device`: 0 at (i, j) for j <= i, -inf for j > i.
Tensor causal_mask(std::int64_t size, Device device) {
  auto values = std::vector<float>(size * size);
  for (std::int64_t i = 0; i < size; i++) {
    for (std::int64_t j = i + 1; j < size; j++) {
      values[i * size + j] = -std::numeric_limits<float>::infinity();
    }
  }
  return tensor(values, Shape{size, size}, device);
}

}  // namespace

CausalSelfAttention::CausalSelfAttention(std::int64_t embed_dim, std::int64_t num_heads,
                                         std::int64_t block_size,
                                         CausalSelfAttentionOptions options)
    : embed_dim_(embed_dim), num_heads_(num_heads), block_size_(block_size), flash_(options.flash) {
  FG_CHECK(embed_dim > 0 && num_heads > 0 && block_size > 0,
           "CausalSelfAttention: sizes must be positive, got embed_dim ", embed_dim, ", num_heads ",
           num_heads, ", block_size ", block_size);
  FG_CHECK(embed_dim % num_heads == 0, "CausalSelfAttention: embed_dim ", embed_dim,
           " is not divisible by num_heads ", num_heads);
  const LinearOptions linear_options{.device = options.device};
  qkv_ = std::make_shared<Linear>(embed_dim, 3 * embed_dim, linear_options);
  proj_ = std::make_shared<Linear>(embed_dim, embed_dim, linear_options);
  register_module("qkv", qkv_);
  register_module("proj", proj_);
  mask_ = causal_mask(block_size, options.device);
}

Tensor CausalSelfAttention::forward(const Tensor& x) {
  FG_CHECK(x.dim() == 3 && x.size(2) == embed_dim_, "CausalSelfAttention: expected input [B, T, ",
           embed_dim_, "], got ", describe(x));
  FG_CHECK(x.size(1) <= block_size_, "CausalSelfAttention: sequence length ", x.size(1),
           " exceeds block_size ", block_size_);
  const std::int64_t batch = x.size(0);
  const std::int64_t seq_len = x.size(1);
  const std::int64_t d = head_dim();
  const Tensor qkv = (*qkv_)(x);
  const Tensor q =
      qkv.slice(2, 0, embed_dim_).view(Shape{batch, seq_len, num_heads_, d}).transpose(1, 2);
  const Tensor k = qkv.slice(2, embed_dim_, 2 * embed_dim_)
                       .view(Shape{batch, seq_len, num_heads_, d})
                       .transpose(1, 2);
  const Tensor v = qkv.slice(2, 2 * embed_dim_, 3 * embed_dim_)
                       .view(Shape{batch, seq_len, num_heads_, d})
                       .transpose(1, 2);
  Tensor y;  // [B, num_heads, T, head_dim]
  if (flash_) {
    y = scaled_dot_product_attention(q, k, v, /*is_causal=*/true);
  } else {
    const Tensor mask_t = mask_.slice(0, 0, seq_len).slice(1, 0, seq_len);
    const Tensor attention =
        F::softmax(matmul(q, k.transpose(2, 3)) / std::sqrt(static_cast<float>(d)) + mask_t, 3);
    y = matmul(attention, v);
  }
  return (*proj_)(y.transpose(1, 2).reshape({batch, seq_len, embed_dim_}));
}

}  // namespace flashgrad::nn
