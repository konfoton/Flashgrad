#pragma once

#include <cstdint>

#include "flashgrad/core/device.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

namespace functional {

// 2-D convolution of x [B, C, H, W] with weight [O, C, k, k] (a square kernel) and an optional
// bias [O] (an undefined Tensor for none), like torch.nn.functional.conv2d. With `padding`
// zeros on every side and a step of `stride`:
//
//   out[b, o, i, j] = bias[o] + sum over c, ki, kj of
//                     weight[o, c, ki, kj] * x[b, c, i * stride - padding + ki,
//                                                  j * stride - padding + kj]
//
// (a cross-correlation: the kernel isn't flipped). The result is a contiguous [B, O, OH, OW]
// with OH = (H + 2 * padding - k) / stride + 1 and OW alike. It is computed as one im2col and
// one matmul, so it is differentiable in x, weight and bias. x may have any strides.
Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor& bias, std::int64_t stride = 1,
              std::int64_t padding = 0);

}  // namespace functional

struct Conv2dOptions {
  std::int64_t stride = 1;        // >= 1
  std::int64_t padding = 0;       // zeros on every side, >= 0
  bool bias = true;               // whether the layer has a bias
  Device device = Device::cpu();  // where the parameters are created
};

// 2-D convolution layer, like torch.nn.Conv2d with a square kernel: forward(x) is
// functional::conv2d(x, weight, bias, stride, padding) for x [B, in_channels, H, W].
//
// weight has shape [out_channels, in_channels, kernel_size, kernel_size] and bias
// [out_channels]. Both start uniform on [-k, k) with k = 1 / sqrt(in_channels * kernel_size^2)
// (the number of inputs of one output), like PyTorch's default and nn::Linear.
//
//   auto conv = std::make_shared<Conv2d>(3, 16, 3, Conv2dOptions{.padding = 1,
//                                                               .device = Device::cuda()});
//   Tensor h = (*conv)(x);   // x [64, 3, 32, 32] -> h [64, 16, 32, 32]
class Conv2d : public Module {
 public:
  // in_channels, out_channels and kernel_size must be positive.
  Conv2d(std::int64_t in_channels, std::int64_t out_channels, std::int64_t kernel_size,
         Conv2dOptions options = {});

  Tensor forward(const Tensor& x) override;

  std::int64_t in_channels() const { return in_channels_; }
  std::int64_t out_channels() const { return out_channels_; }
  std::int64_t kernel_size() const { return kernel_size_; }
  std::int64_t stride() const { return stride_; }
  std::int64_t padding() const { return padding_; }
  const Tensor& weight() const { return weight_; }
  const Tensor& bias() const { return bias_; }  // undefined without a bias

 private:
  std::int64_t in_channels_;
  std::int64_t out_channels_;
  std::int64_t kernel_size_;
  std::int64_t stride_;
  std::int64_t padding_;
  Tensor weight_;
  Tensor bias_;
};

}  // namespace flashgrad::nn
