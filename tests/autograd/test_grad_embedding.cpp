#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "gradcheck.h"
#include "reference.h"

namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;
using gradcheck::Values;

void check_embedding(const Tensor& weight, const Tensor& indices) {
  const std::vector<float> idx = indices.to_vector();
  const std::int64_t rows = weight.size(0);
  const std::int64_t dim = weight.size(1);
  const auto op = [](const std::vector<Tensor>& in) { return fg::embedding(in[0], in[1]); };
  const auto reference = [&](const std::vector<Values>& in) {
    return ref::embedding(in[0], rows, dim, idx);
  };
  EXPECT_TRUE(gradcheck::check(op, reference, {weight, indices}, {.requires_grad = {true, false}}))
      << fg::describe(weight) << " looked up by " << fg::describe(indices);
}

TEST(EmbeddingGrads, RepeatedAndUnusedRows) {
  SKIP_IF_NO_CUDA();
  const fg::Device gpu = fg::Device::cuda();
  // Row 2 is looked up three times, row 1 never (its gradient is 0).
  check_embedding(ref::random_cuda({4, 3}, 1), fg::tensor({2, 0, 2, 3, 2}, gpu));
  check_embedding(ref::random_cuda({5, 2}, 2), fg::tensor({4, 0, 0, 1, 4, 3}, {2, 3}, gpu));
  check_embedding(ref::random_cuda({3, 4}, 3), fg::tensor({1}, {}, gpu));  // 0-dim index
}

TEST(EmbeddingGrads, NonContiguousInputs) {
  SKIP_IF_NO_CUDA();
  const fg::Device gpu = fg::Device::cuda();
  const Tensor weight = ref::random_cuda({4, 6}, 4).t();  // [6, 4]
  const Tensor indices = fg::tensor({0, 5, 5, 1, 2, 0}, {2, 3}, gpu).t();
  check_embedding(weight, indices);
  check_embedding(weight, fg::tensor({3, 1}, {1, 2}, gpu).expand({3, 2}));
}

TEST(EmbeddingGrads, NonContiguousOutputGradient) {
  SKIP_IF_NO_CUDA();
  // sum's backward passes an expanded (stride 0) gradient to embedding.
  const Tensor weight = ref::random_cuda({3, 2}, 5).requires_grad_();
  fg::sum(fg::embedding(weight, fg::tensor({0, 2, 2}, fg::Device::cuda()))).backward();
  EXPECT_TRUE(ref::close(weight.grad().to_vector(), {1, 1, 0, 0, 2, 2}, 0.0, 0.0));
}

TEST(EmbeddingGrads, ManyLookupsOfOneRowAccumulate) {
  SKIP_IF_NO_CUDA();
  // 100000 atomic adds into one row.
  const Tensor weight = ref::random_cuda({2, 3}, 6).requires_grad_();
  const Tensor indices = fg::ones({100000}, {.device = fg::Device::cuda()});
  fg::sum(fg::embedding(weight, indices)).backward();
  EXPECT_TRUE(ref::close(weight.grad().to_vector(), {0, 0, 0, 1e5, 1e5, 1e5}, 1e-6, 0.0));
}

TEST(EmbeddingGrads, InvalidIndicesGetNoGradient) {
  SKIP_IF_NO_CUDA();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor weight = ref::random_cuda({2, 2}, 7).requires_grad_();
  const Tensor out = fg::embedding(weight, fg::tensor({1, -1, 2, nan}, fg::Device::cuda()));
  out.backward(fg::ones(out.shape(), {.device = fg::Device::cuda()}));
  EXPECT_TRUE(ref::close(weight.grad().to_vector(), {0, 0, 1, 1}, 0.0, 0.0));
}

TEST(EmbeddingGrads, NoGraphWithoutRequiresGrad) {
  SKIP_IF_NO_CUDA();
  const Tensor out = fg::embedding(ref::random_cuda({3, 2}, 8), fg::tensor({0}, fg::Device::cuda()));
  EXPECT_FALSE(out.requires_grad());
}

}  // namespace
