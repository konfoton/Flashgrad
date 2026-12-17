#include "flashgrad/nn/transformer.h"

#include <cstdint>
#include <memory>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/nn/functional.h"

namespace flashgrad::nn {

namespace F = functional;

// ---- FeedForward ----------------------------------------------------------------------

FeedForward::FeedForward(std::int64_t embed_dim, FeedForwardOptions options)
    : embed_dim_(embed_dim) {
  FG_CHECK(embed_dim > 0, "FeedForward: embed_dim must be positive, got ", embed_dim);
  const LinearOptions linear_options{.device = options.device};
  fc_ = std::make_shared<Linear>(embed_dim, 4 * embed_dim, linear_options);
  proj_ = std::make_shared<Linear>(4 * embed_dim, embed_dim, linear_options);
  register_module("fc", fc_);
  register_module("proj", proj_);
}

Tensor FeedForward::forward(const Tensor& x) {
  return proj_->forward(F::gelu(fc_->forward(x)));
}

// ---- Block ----------------------------------------------------------------------------

Block::Block(std::int64_t embed_dim, std::int64_t num_heads, std::int64_t block_size,
             BlockOptions options) {
  ln1_ = std::make_shared<LayerNorm>(embed_dim, LayerNormOptions{.device = options.device});
  attn_ = std::make_shared<CausalSelfAttention>(
      embed_dim, num_heads, block_size, CausalSelfAttentionOptions{.device = options.device});
  ln2_ = std::make_shared<LayerNorm>(embed_dim, LayerNormOptions{.device = options.device});
  mlp_ = std::make_shared<FeedForward>(embed_dim, FeedForwardOptions{.device = options.device});
  register_module("ln1", ln1_);
  register_module("attn", attn_);
  register_module("ln2", ln2_);
  register_module("mlp", mlp_);
}

Tensor Block::forward(const Tensor& x) {
  const Tensor att_out = x + attn_->forward(ln1_->forward(x));
  return att_out + mlp_->forward(ln2_->forward(att_out));
}

}  // namespace flashgrad::nn
