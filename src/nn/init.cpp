#include "nn/init.h"

#include <vector>

#include "flashgrad/core/random.h"

namespace flashgrad::nn::detail {

Tensor uniform(const Shape& shape, float bound, Device device) {
  std::vector<float> values = rand(shape).to_vector();
  for (float& v : values) v = 2.0f * bound * v - bound;
  return tensor(values, shape, device);
}

}  // namespace flashgrad::nn::detail
