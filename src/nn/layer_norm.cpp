#include "flashgrad/nn/layer_norm.h"

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"

namespace flashgrad::nn {

LayerNorm::LayerNorm(std::int64_t normalized_shape, LayerNormOptions options)
    : normalized_shape_(normalized_shape), eps_(options.eps) {
  FG_CHECK(normalized_shape > 0, "LayerNorm: normalized_shape must be positive, got ",
           normalized_shape);
  FG_CHECK(options.eps >= 0.0f, "LayerNorm: eps must be non-negative, got ", options.eps);
  if (options.elementwise_affine) {
    weight_ = register_parameter("weight", ones({normalized_shape}, {.device = options.device}));
    if (options.bias) {
      bias_ = register_parameter("bias", zeros({normalized_shape}, {.device = options.device}));
    }
  }
}

Tensor LayerNorm::forward(const Tensor& x) {
  FG_CHECK(x.dim() >= 1 && x.size(-1) == normalized_shape_, "LayerNorm: expected input [..., ",
           normalized_shape_, "], got ", describe(x));
  return layer_norm(x, weight_, bias_, eps_);
}

}  // namespace flashgrad::nn
