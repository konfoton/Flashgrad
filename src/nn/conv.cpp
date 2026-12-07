#include "flashgrad/nn/conv.h"

#include <cmath>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "nn/init.h"

namespace flashgrad::nn {

namespace functional {

Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor& bias, std::int64_t stride,
              std::int64_t padding) {
  FG_CHECK(x.dim() == 4, "conv2d: expected x [batch, channels, height, width], got ", describe(x));
  FG_CHECK(weight.dim() == 4 && weight.size(2) == weight.size(3),
           "conv2d: expected weight [out_channels, in_channels, k, k], got ", describe(weight));
  FG_CHECK(x.size(1) == weight.size(1), "conv2d: x has ", x.size(1),
           " channels but weight expects ", weight.size(1), "; got ", describe(x), " and ",
           describe(weight));
  FG_CHECK(!bias.defined() || (bias.dim() == 1 && bias.size(0) == weight.size(0)),
           "conv2d: expected bias [", weight.size(0), "], got ", describe(bias));
  const std::int64_t k = weight.size(2);
  const std::int64_t out_channels = weight.size(0);
  const std::int64_t b = x.size(0);
  const Tensor cols = im2col(x, k, stride, padding);
  const std::int64_t oh = (x.size(2) + 2 * padding - k) / stride + 1;
  const std::int64_t ow = (x.size(3) + 2 * padding - k) / stride + 1;
  Tensor out = matmul(cols, weight.reshape({out_channels, -1}).t());
  if (bias.defined()) out = out + bias;
  return out.view({b, oh, ow, out_channels}).permute({0, 3, 1, 2}).contiguous();
}

}  // namespace functional

Conv2d::Conv2d(std::int64_t in_channels, std::int64_t out_channels, std::int64_t kernel_size,
               Conv2dOptions options)
    : in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(options.stride),
      padding_(options.padding) {
  FG_CHECK(in_channels > 0 && out_channels > 0 && kernel_size > 0,
           "Conv2d: in_channels, out_channels and kernel_size must be positive, got ", in_channels,
           ", ", out_channels, " and ", kernel_size);
  FG_CHECK(options.stride >= 1, "Conv2d: stride must be at least 1, got ", options.stride);
  FG_CHECK(options.padding >= 0, "Conv2d: padding must be non-negative, got ", options.padding);
  const float bound = 1.0f / std::sqrt(static_cast<float>(in_channels * kernel_size * kernel_size));
  const Shape weight_shape = {out_channels, in_channels, kernel_size, kernel_size};
  weight_ = register_parameter("weight", detail::uniform(weight_shape, bound, options.device));
  if (options.bias) {
    bias_ = register_parameter("bias", detail::uniform({out_channels}, bound, options.device));
  }
}

Tensor Conv2d::forward(const Tensor& x) {
  return functional::conv2d(x, weight_, bias_, stride_, padding_);
}

}  // namespace flashgrad::nn
