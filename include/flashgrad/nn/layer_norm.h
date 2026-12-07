#pragma once

#include <cstdint>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

struct LayerNormOptions {
  float eps = 1e-5f;               // added to the variance, >= 0
  bool elementwise_affine = true;  // learn a per-feature scale (weight)
  bool bias = true;                // and shift (bias); ignored without elementwise_affine
  Device device = Device::cpu();   // where the parameters are created
};

// Layer normalization over the last dimension, like torch.nn.LayerNorm(normalized_shape):
// each row of `normalized_shape` features is shifted to mean 0 and scaled to variance 1, then
// multiplied by `weight` and shifted by `bias` (see flashgrad::layer_norm).
//
// weight [normalized_shape] starts at ones and bias [normalized_shape] at zeros, so a new
// layer only normalizes.
//
//   auto ln = std::make_shared<LayerNorm>(768, LayerNormOptions{.device = Device::cuda()});
//   Tensor y = (*ln)(x);   // x [batch, seq, 768] -> y [batch, seq, 768]
class LayerNorm : public Module {
 public:
  // normalized_shape must be positive and eps non-negative.
  explicit LayerNorm(std::int64_t normalized_shape, LayerNormOptions options = {});

  // x must have at least one dimension, with x.size(-1) == normalized_shape; the result has
  // the shape of x.
  Tensor forward(const Tensor& x) override;

  std::int64_t normalized_shape() const { return normalized_shape_; }
  float eps() const { return eps_; }
  const Tensor& weight() const { return weight_; }  // undefined without elementwise_affine
  const Tensor& bias() const { return bias_; }      // undefined without a bias

 private:
  std::int64_t normalized_shape_;
  float eps_;
  Tensor weight_;
  Tensor bias_;
};

}  // namespace flashgrad::nn
