#include "flashgrad/nn/clip_grad.h"

#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/device.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"

namespace flashgrad::nn {

namespace {

constexpr float kEps = 1e-6f;  // keeps max_norm / total finite when every gradient is zero

}  // namespace

Tensor clip_grad_norm_(const std::vector<Tensor>& parameters, float max_norm) {
  FG_CHECK(max_norm > 0.0f, "clip_grad_norm_: max_norm must be positive, got ", max_norm);
  const NoGradGuard no_grad;
  std::vector<Tensor> grads;
  for (const Tensor& parameter : parameters) {
    const Tensor grad = parameter.grad();
    if (grad.defined()) grads.push_back(grad);
  }
  if (grads.empty()) return zeros({});

  const Device device = grads.front().device();
  FG_CHECK(device.is_cuda(), "clip_grad_norm_: gradients must be CUDA tensors, got ",
           describe(grads.front()));
  Tensor squares = zeros({}, {.device = device});
  for (const Tensor& grad : grads) {
    FG_CHECK(grad.device() == device, "clip_grad_norm_: gradients on different devices, ",
             describe(grads.front()), " and ", describe(grad));
    squares = squares + sum(grad * grad);
  }
  // ops.h has no sqrt kernel: sqrt(x) = exp(0.5 * log(x)), which gives 0 for x == 0.
  const Tensor total = exp(log(squares) * 0.5f);
  // min(1, max_norm / (total + eps)) = 1 / max(1, (total + eps) / max_norm), all on the device.
  const Tensor scale = reciprocal(maximum(ones({}, {.device = device}), (total + kEps) / max_norm));
  for (const Tensor& grad : grads) grad.mul_(scale);
  return total;
}

}  // namespace flashgrad::nn
