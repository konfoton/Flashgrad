#include "flashgrad/nn/rms_norm.h"

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"

namespace flashgrad::nn {

RMSNorm::RMSNorm(std::int64_t dim, RMSNormOptions options) : dim_(dim), eps_(options.eps) {
  FG_CHECK(dim > 0, "RMSNorm: dim must be positive, got ", dim);
  FG_CHECK(options.eps >= 0.0f, "RMSNorm: eps must be non-negative, got ", options.eps);
  weight_ = register_parameter("weight", ones({dim}, {.device = options.device}));
}

Tensor RMSNorm::forward(const Tensor& x) {
  FG_CHECK(x.dim() >= 1 && x.size(x.dim() - 1) == dim_, "RMSNorm: expected input [..., ", dim_,
           "], got ", describe(x));
  return rms_norm(x, weight_, eps_);
}

}  // namespace flashgrad::nn
