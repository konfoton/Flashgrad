#pragma once

#include <cstdint>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

struct RMSNormOptions {
  float eps = 1e-6f;              // added to mean(x^2) before the square root
  Device device = Device::cpu();  // where the weight is created
};

// RMSNorm over the last dimension, like torch.nn.RMSNorm and LLaMA's norm layers:
//   y = x / sqrt(mean(x^2) + eps) * weight
// with a learned `weight` [dim] that starts at ones. forward(x) takes x of shape [..., dim]
// and returns the same shape (see flashgrad::rms_norm).
//
//   auto norm = std::make_shared<RMSNorm>(64, RMSNormOptions{.device = Device::cuda()});
//   Tensor h = (*norm)(x);   // x [batch, seq, 64] -> h [batch, seq, 64]
class RMSNorm : public Module {
 public:
  // dim must be positive, eps non-negative.
  explicit RMSNorm(std::int64_t dim, RMSNormOptions options = {});

  Tensor forward(const Tensor& x) override;

  std::int64_t dim() const { return dim_; }
  float eps() const { return eps_; }
  const Tensor& weight() const { return weight_; }

 private:
  std::int64_t dim_;
  float eps_;
  Tensor weight_;
};

}  // namespace flashgrad::nn
