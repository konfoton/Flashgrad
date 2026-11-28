#pragma once

#include <cstdint>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

struct EmbeddingOptions {
  float init_std = 1.0f;          // weight starts as N(0, init_std^2); GPT-2 uses 0.02
  Device device = Device::cpu();  // where the weight is created
};

// Lookup table of learned vectors, like torch.nn.Embedding: row i of `weight`
// [num_embeddings, embedding_dim] is the vector of token (or position) i.
//
// forward(indices) takes indices of any shape, holding row numbers as floats (every tensor
// is float32), and returns indices.shape + [embedding_dim]. Indices outside
// [0, num_embeddings) aren't checked on the host; they give NaN rows (see flashgrad::embedding).
// The weight starts normally distributed with mean 0 and standard deviation init_std (1 by
// default, like PyTorch), from the default generator.
//
//   auto tok = std::make_shared<Embedding>(vocab, 64, EmbeddingOptions{.device = Device::cuda()});
//   Tensor x = (*tok)(ids);   // ids [batch, seq] -> x [batch, seq, 64]
class Embedding : public Module {
 public:
  // num_embeddings and embedding_dim must be positive, init_std non-negative.
  Embedding(std::int64_t num_embeddings, std::int64_t embedding_dim, EmbeddingOptions options = {});

  Tensor forward(const Tensor& indices) override;

  std::int64_t num_embeddings() const { return num_embeddings_; }
  std::int64_t embedding_dim() const { return embedding_dim_; }
  const Tensor& weight() const { return weight_; }

 private:
  std::int64_t num_embeddings_;
  std::int64_t embedding_dim_;
  Tensor weight_;
};

}  // namespace flashgrad::nn
