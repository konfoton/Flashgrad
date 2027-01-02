#pragma once

#include <vector>

#include "flashgrad/core/tensor.h"

namespace flashgrad::nn {

// Scales the gradients of `parameters` in place so that their global L2 norm (the norm of all
// gradients taken together) is at most max_norm, like torch.nn.utils.clip_grad_norm_:
//
//   total = sqrt(sum over parameters of sum(grad^2))
//   grad  = grad * min(1, max_norm / (total + 1e-6))
//
// Returns total, the norm before clipping, as a 0-dim tensor on the gradients' device. Nothing
// is copied to the host, so the call doesn't synchronize; read the norm with item() when it's
// needed (e.g. for logging). Parameters without a gradient are skipped; with no gradients at
// all, it returns 0 (a CPU tensor). The gradients must be CUDA tensors on one device, and
// max_norm must be positive. Call it between backward() and the optimizer's step():
//
//   loss.backward();
//   nn::clip_grad_norm_(model.parameters(), 1.0f);
//   optimizer.step();
Tensor clip_grad_norm_(const std::vector<Tensor>& parameters, float max_norm);

}  // namespace flashgrad::nn
