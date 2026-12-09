#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "reference.h"

// flashgrad::im2col (forward), against ref::im2col. It only copies values, so the comparisons
// are exact.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;

struct Geometry {
  fg::Shape shape;  // [B, C, H, W]
  std::int64_t kernel_size;
  std::int64_t stride;
  std::int64_t padding;
};

std::int64_t out_size(std::int64_t size, const Geometry& g) {
  return (size + 2 * g.padding - g.kernel_size) / g.stride + 1;
}

// Compares im2col(x) with the reference; x may be any view of shape g.shape.
void check(const Tensor& x, const Geometry& g) {
  const Tensor cols = fg::im2col(x, g.kernel_size, g.stride, g.padding);
  const std::int64_t rows = g.shape[0] * out_size(g.shape[2], g) * out_size(g.shape[3], g);
  const std::int64_t row_length = g.shape[1] * g.kernel_size * g.kernel_size;
  ASSERT_EQ(cols.shape(), fg::Shape({rows, row_length}));
  EXPECT_TRUE(cols.is_contiguous());
  EXPECT_TRUE(ref::close(cols.to_vector(),
                         ref::im2col(x.to_vector(), g.shape, g.kernel_size, g.stride, g.padding),
                         0.0, 0.0))
      << fg::describe(x) << ", kernel_size " << g.kernel_size << ", stride " << g.stride
      << ", padding " << g.padding;
}

const std::vector<Geometry> kGeometries = {
    {{1, 1, 4, 4}, 3, 1, 0},                              // smallest case
    {{2, 3, 5, 5}, 3, 1, 1},                              // "same" padding: OH = H
    {{2, 2, 7, 6}, 3, 2, 1},                              // stride 2, H != W
    {{1, 3, 8, 8}, 5, 2, 2},    {{3, 4, 6, 6}, 1, 1, 0},  // 1x1 kernel
    {{2, 2, 5, 7}, 2, 2, 0},  // windows don't overlap, the last column is skipped
    {{1, 1, 3, 3}, 5, 1, 2},  // kernel larger than the image, fits thanks to the padding
    {{1, 2, 4, 4}, 4, 3, 1},  // a single window
    {{2, 1, 9, 9}, 2, 3, 0},  // stride > kernel: some pixels are in no window
    {{4, 16, 12, 12}, 3, 1, 1},
};

TEST(Im2colOp, MatchesReference) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 1;
  for (const Geometry& g : kGeometries) check(ref::random_cuda(g.shape, seed++), g);
}

TEST(Im2colOp, NonContiguousInputs) {
  SKIP_IF_NO_CUDA();
  const Geometry g{{2, 3, 6, 5}, 3, 1, 1};
  // Channels-last storage [B, H, W, C] seen as [B, C, H, W].
  check(ref::random_cuda({2, 6, 5, 3}, 20).permute({0, 3, 1, 2}), g);
  // Every other row and column of a larger image.
  check(ref::random_cuda({2, 3, 12, 10}, 21).slice(2, 0, 12, 2).slice(3, 0, 10, 2), g);
  // One channel broadcast to three (stride 0).
  check(ref::random_cuda({2, 1, 6, 5}, 22).expand({2, 3, 6, 5}), g);
}

TEST(Im2colOp, OneByOneKernelIsAChannelsLastReshape) {
  SKIP_IF_NO_CUDA();
  // With k = 1, stride 1 and no padding, row (b, i, j) is just the channels of pixel (i, j).
  const Tensor x = ref::random_cuda({2, 5, 3, 4}, 30);
  const Tensor expected = x.permute({0, 2, 3, 1}).reshape({2 * 3 * 4, 5});
  EXPECT_EQ(fg::im2col(x, 1).to_vector(), expected.to_vector());
}

TEST(Im2colOp, PaddingIsZero) {
  SKIP_IF_NO_CUDA();
  // A 1x1 image of ones with padding 1 and a 3x3 kernel: one window, only its center is 1.
  const Tensor x = fg::ones({1, 1, 1, 1}, {.device = fg::Device::cuda()});
  EXPECT_EQ(fg::im2col(x, 3, 1, 1).to_vector(), std::vector<float>({0, 0, 0, 0, 1, 0, 0, 0, 0}));
}

TEST(Im2colOp, EmptyBatch) {
  SKIP_IF_NO_CUDA();
  const Tensor cols = fg::im2col(fg::zeros({0, 3, 4, 4}, {.device = fg::Device::cuda()}), 3);
  EXPECT_EQ(cols.shape(), fg::Shape({0, 27}));
}

TEST(Im2colOp, RejectsInvalidArguments) {
  // A CPU tensor is rejected before any CUDA call.
  EXPECT_THROW(fg::im2col(fg::zeros({1, 1, 4, 4}), 3), fg::Error);
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  const Tensor x = fg::zeros({1, 2, 4, 4}, gpu);
  EXPECT_THROW(fg::im2col(fg::zeros({2, 4, 4}, gpu), 3), fg::Error);  // not 4-D
  EXPECT_THROW(fg::im2col(x, 0), fg::Error);                          // kernel_size
  EXPECT_THROW(fg::im2col(x, 3, 0), fg::Error);                       // stride
  EXPECT_THROW(fg::im2col(x, 3, 1, -1), fg::Error);                   // padding
  EXPECT_THROW(fg::im2col(x, 5), fg::Error);                          // kernel > image
  EXPECT_NO_THROW(fg::im2col(x, 5, 1, 1));                            // fits with padding
}

}  // namespace
