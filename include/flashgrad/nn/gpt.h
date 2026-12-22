#pragma once

#include <cstdint>
#include <memory>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/embedding.h"
#include "flashgrad/nn/layer_norm.h"
#include "flashgrad/nn/module.h"
#include "flashgrad/nn/sequential.h"

namespace flashgrad::nn {

// The size of a GPT. The defaults are nanoGPT's character-level Shakespeare model.
struct GPTConfig {
  std::int64_t vocab_size = 65;   // V: number of distinct tokens
  std::int64_t block_size = 256;  // longest sequence (context length)
  std::int64_t embed_dim = 384;   // C: width of the residual stream
  std::int64_t num_heads = 6;     // H: attention heads per block; must divide embed_dim
  std::int64_t num_layers = 6;    // N: number of blocks
  Device device = Device::cpu();  // where the parameters are created
  bool flash = true;              // attention kernels: see CausalSelfAttentionOptions
};

// A decoder-only transformer like GPT-2. For token indices [B, T] (T <= block_size, indices
// stored as floats) forward returns the logits [B, T, vocab_size] of the next token at every
// position:
//
//   x      = tok_emb(indices) + pos_emb(0 .. T-1)      [B, T, C]
//   x      = blocks(x)                                 N pre-norm Blocks
//   logits = ln_f(x) @ tok_emb.weight^T                [B, T, V]
//
// The output projection shares its weight with the token embedding (weight tying), so it has
// no parameters of its own. Initialization follows GPT-2: embeddings N(0, 0.02^2), and the
// output projections of attention and the MLP in every block scaled by 1 / sqrt(2 N), since
// each block adds two of them to the residual stream.
class GPT : public Module {
 public:
  // Every size must be positive and num_heads must divide embed_dim.
  explicit GPT(GPTConfig config);

  Tensor forward(const Tensor& indices) override;

  const GPTConfig& config() const { return config_; }

 private:
  GPTConfig config_;
  std::shared_ptr<Embedding> tok_emb_;  // [vocab_size, embed_dim], also the output projection
  std::shared_ptr<Embedding> pos_emb_;  // [block_size, embed_dim]
  std::shared_ptr<Sequential> blocks_;  // num_layers Blocks
  std::shared_ptr<LayerNorm> ln_f_;     // final LayerNorm before the output projection
};

}  // namespace flashgrad::nn
