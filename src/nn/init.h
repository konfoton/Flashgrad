#pragma once

#include "flashgrad/core/device.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"

// Parameter initialization shared by the nn modules.
namespace flashgrad::nn::detail {

// A tensor of `shape` on `device`, uniform on [-bound, bound). The values come from the default
// generator (flashgrad::manual_seed makes them reproducible); they are drawn on the host.
Tensor uniform(const Shape& shape, float bound, Device device);

}  // namespace flashgrad::nn::detail
