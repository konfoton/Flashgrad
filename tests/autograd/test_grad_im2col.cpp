#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "gradcheck.h"
#include "reference.h"

// The backward of flashgrad::im2col (col2im), against finite differences of ref::im2col.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;
using gradcheck::Values;

void check_im2col(const Tensor& x, std::int64_t k, std::int64_t stride, std::int64_t padding) {
  const fg::Shape shape = x.shape();
  const auto op = [=](const std::vector<Tensor>& in) {
    return fg::im2col(in[0], k, stride, padding);
  };
  const auto reference = [&](const std::vector<Values>& in) {
    return ref::im2col(in[0], shape, k, stride, padding);
  };
  EXPECT_TRUE(gradcheck::check(op, reference, {x}))
      << fg::describe(x) << ", kernel_size " << k << ", stride " << stride << ", padding "
      << padding;
}

TEST(Im2colGrads, Geometries) {
  SKIP_IF_NO_CUDA();
  check_im2col(ref::random_cuda({1, 1, 4, 4}, 1), 3, 1, 0);  // overlapping windows
  check_im2col(ref::random_cuda({2, 2, 5, 5}, 2), 3, 1, 1);  // padding
  check_im2col(ref::random_cuda({1, 2, 7, 6}, 3), 3, 2, 1);  // stride 2
  check_im2col(ref::random_cuda({2, 1, 5, 7}, 4), 2, 2, 0);  // the last column is in no window
  check_im2col(ref::random_cuda({1, 1, 7, 7}, 5), 2, 3, 0);  // gaps between the windows
  check_im2col(ref::random_cuda({1, 1, 3, 3}, 6), 5, 1, 2);  // kernel larger than the image
  check_im2col(ref::random_cuda({1, 3, 4, 4}, 7), 1, 1, 0);  // 1x1 kernel
}

TEST(Im2colGrads, NonContiguousInput) {
  SKIP_IF_NO_CUDA();
  check_im2col(ref::random_cuda({1, 5, 4, 2}, 8).permute({0, 3, 1, 2}), 3, 1, 1);
}

TEST(Im2colGrads, EachPixelGetsOneForEveryWindowItIsIn) {
  SKIP_IF_NO_CUDA();
  // sum(im2col(x)) counts every copy of a pixel once, so its gradient is the number of
  // windows that contain the pixel. 4x4 image, 3x3 kernel, stride 1: 2x2 windows.
  const Tensor x = fg::zeros({1, 1, 4, 4}, {.device = fg::Device::cuda()}).requires_grad_();
  fg::sum(fg::im2col(x, 3)).backward();
  EXPECT_EQ(x.grad().to_vector(), std::vector<float>({1, 2, 2, 1,  //
                                                      2, 4, 4, 2,  //
                                                      2, 4, 4, 2,  //
                                                      1, 2, 2, 1}));
}

TEST(Im2colGrads, PixelsInNoWindowGetZero) {
  SKIP_IF_NO_CUDA();
  // 2x2 windows with stride 3 on a 5x5 image cover rows and columns 0-1 and 3-4, so row and
  // column 2 are in no window.
  const Tensor x = fg::zeros({1, 1, 5, 5}, {.device = fg::Device::cuda()}).requires_grad_();
  fg::sum(fg::im2col(x, 2, 3)).backward();
  EXPECT_EQ(x.grad().to_vector(), std::vector<float>({1, 1, 0, 1, 1,  //
                                                      1, 1, 0, 1, 1,  //
                                                      0, 0, 0, 0, 0,  //
                                                      1, 1, 0, 1, 1,  //
                                                      1, 1, 0, 1, 1}));
}

}  // namespace
