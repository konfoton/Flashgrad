#include "flashgrad/nn/embedding.h"

#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"

namespace flashgrad::nn {

Embedding::Embedding(std::int64_t num_embeddings, std::int64_t embedding_dim,
                     EmbeddingOptions options)
    : num_embeddings_(num_embeddings), embedding_dim_(embedding_dim) {
  FG_CHECK(num_embeddings > 0 && embedding_dim > 0, "Embedding: sizes must be positive, got ",
           num_embeddings, " and ", embedding_dim);
  FG_CHECK(options.init_std >= 0.0f, "Embedding: init_std must be non-negative, got ",
           options.init_std);
  const Shape shape = std::vector<std::int64_t>{num_embeddings, embedding_dim};
  std::vector<float> values = randn(shape).to_vector();
  for (float& v : values) v *= options.init_std;
  weight_ = register_parameter("weight", tensor(values, shape, options.device));
}

Tensor Embedding::forward(const Tensor& indices) { return embedding(weight_, indices); }

}  // namespace flashgrad::nn
