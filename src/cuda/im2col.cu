#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "cuda/memory.h"
#include "cuda/ops.h"
#include "flashgrad/cuda/check.h"

// im2col (the windows of an image as rows of a matrix) and its backward, col2im.
//
// Both kernels use one thread per output element in a grid-stride loop. im2col walks the
// [B * OH * OW, C * k * k] matrix, so consecutive threads write consecutive floats of one
// row. col2im walks the pixels of grad_x and gathers the entries copied from each pixel, so
// every pixel is written once, without atomics, and the result is deterministic.
namespace flashgrad::cuda::detail {

namespace {

constexpr std::uint32_t kThreads = 256;

std::uint32_t blocks_for(std::int64_t n) {
  return static_cast<std::uint32_t>(std::min((n + kThreads - 1) / kThreads, kMaxBlocks));
}

// Strides (in elements) of the input x [B, C, H, W].
struct Strides4 {
  std::int64_t batch;
  std::int64_t channel;
  std::int64_t row;
  std::int64_t col;
};

// Division by a fixed divisor d > 0 that is known only at launch time but is the same for
// every thread. The general version divides; the int32 one replaces the division by a
// multiplication and a shift (Granlund & Montgomery, 1994): with 2^shift >= d and
//
//   multiplier = 2^32 * (2^shift - d) / d + 1,   n / d = (umulhi(n, multiplier) + n) >> shift,
//
// exactly, for every 0 <= n < 2^31 (umulhi = the high 32 bits of the 64-bit product). The
// constructor runs on the host, once per launch; divide() is 3 instructions on the device
// instead of the ~20 of an int32 division.
template <typename Index>
struct Divider {
  explicit Divider(Index d) : divisor(d) {}
  __device__ Index divide(Index n) const { return n / divisor; }
  Index divisor;
};

template <>
struct Divider<std::int32_t> {
  explicit Divider(std::int32_t d) : divisor(d) {
    while ((std::uint64_t{1} << shift) < static_cast<std::uint64_t>(d)) ++shift;
    multiplier = static_cast<std::uint32_t>(
        ((std::uint64_t{1} << 32) * ((std::uint64_t{1} << shift) - static_cast<std::uint64_t>(d))) /
            static_cast<std::uint64_t>(d) +
        1);
  }
  // n must be in [0, 2^31).
  __device__ std::int32_t divide(std::int32_t n) const {
    const auto u = static_cast<std::uint32_t>(n);
    return static_cast<std::int32_t>((__umulhi(u, multiplier) + u) >> shift);
  }
  std::int32_t divisor;
  std::uint32_t multiplier = 0;
  std::uint32_t shift = 0;
};

template <typename Index>
__global__ void im2col_kernel(float* __restrict__ cols, const float* __restrict__ x,
                              Conv2dGeometry g, Strides4 xs, std::int64_t n,
                              Divider<Index> by_row_length, Divider<Index> by_out_width,
                              Divider<Index> by_out_height, Divider<Index> by_k) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const auto out_width = static_cast<Index>(g.out_width);
  const auto out_height = static_cast<Index>(g.out_height);
  const auto width = static_cast<Index>(g.width);
  const auto height = static_cast<Index>(g.height);
  const auto stride = static_cast<Index>(g.stride);
  const auto padding = static_cast<Index>(g.padding);
  const auto k = static_cast<Index>(g.kernel_size);
  const auto row_length = static_cast<Index>(g.channels * g.kernel_size * g.kernel_size);
  const auto batch_stride = static_cast<Index>(xs.batch);
  const auto channel_stride = static_cast<Index>(xs.channel);
  const auto row_stride = static_cast<Index>(xs.row);
  const auto col_stride = static_cast<Index>(xs.col);
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += step) {
    // Row (b, oh, ow) and column (c, ki, kj) of element i, then the pixel it copies (0 in the
    // padding). All index math is in Index: int32 is several times cheaper to divide.
    const auto e = static_cast<Index>(i);
    const Index row = by_row_length.divide(e);
    const Index col = e - row * row_length;
    const Index row_rest = by_out_width.divide(row);  // b * OH + oh
    const Index ow = row - row_rest * out_width;
    const Index b = by_out_height.divide(row_rest);
    const Index oh = row_rest - b * out_height;
    const Index col_rest = by_k.divide(col);  // c * k + ki
    const Index kj = col - col_rest * k;
    const Index c = by_k.divide(col_rest);
    const Index ki = col_rest - c * k;
    const Index y = oh * stride - padding + ki;
    const Index x_pos = ow * stride - padding + kj;
    const bool in_image = 0 <= y && y < height && 0 <= x_pos && x_pos < width;
    cols[i] = in_image
                  ? x[b * batch_stride + c * channel_stride + y * row_stride + x_pos * col_stride]
                  : 0.0f;
  }
}

template <typename Index>
__global__ void col2im_kernel(float* __restrict__ grad_x, const float* __restrict__ grad_cols,
                              Conv2dGeometry g, std::int64_t n, Divider<Index> by_width,
                              Divider<Index> by_height, Divider<Index> by_channels,
                              Divider<Index> by_stride) {
  const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const auto width = static_cast<Index>(g.width);
  const auto height = static_cast<Index>(g.height);
  const auto channels = static_cast<Index>(g.channels);
  const auto stride = static_cast<Index>(g.stride);
  const auto padding = static_cast<Index>(g.padding);
  const auto out_width = static_cast<Index>(g.out_width);
  const auto out_height = static_cast<Index>(g.out_height);
  const auto k = static_cast<Index>(g.kernel_size);
  const auto row_length = static_cast<Index>(g.channels * g.kernel_size * g.kernel_size);
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += step) {
    // Pixel (b, c, y, x_pos) of element i.
    const auto e = static_cast<Index>(i);
    const Index rest_x = by_width.divide(e);  // (b * C + c) * H + y
    const Index x_pos = e - rest_x * width;
    const Index rest_y = by_height.divide(rest_x);  // b * C + c
    const Index y = rest_x - rest_y * height;
    const Index b = by_channels.divide(rest_y);
    const Index c = rest_y - b * channels;
    // The pixel is entry (ki, kj) of the window at (oh, ow) when
    // y = oh * stride - padding + ki, i.e. oh = (y + padding - ki) / stride exactly.
    float sum = 0.0f;
    for (Index ki = 0; ki < k; ++ki) {
      const Index top = y + padding - ki;
      if (top < 0) continue;
      const Index oh = by_stride.divide(top);
      if (top != oh * stride || oh >= out_height) continue;
      for (Index kj = 0; kj < k; ++kj) {
        const Index left = x_pos + padding - kj;
        if (left < 0) continue;
        const Index ow = by_stride.divide(left);
        if (left != ow * stride || ow >= out_width) continue;
        const Index row = (b * out_height + oh) * out_width + ow;
        const Index col = (c * k + ki) * k + kj;
        sum += grad_cols[row * row_length + col];
      }
    }
    grad_x[i] = sum;
  }
}

template <typename Index>
void launch_im2col(const Tensor& cols, const Tensor& x, const Conv2dGeometry& g, const Strides4& xs,
                   std::int64_t n, StreamHandle stream) {
  const Divider<Index> by_row_length(
      static_cast<Index>(g.channels * g.kernel_size * g.kernel_size));
  const Divider<Index> by_out_width(static_cast<Index>(g.out_width));
  const Divider<Index> by_out_height(static_cast<Index>(g.out_height));
  const Divider<Index> by_k(static_cast<Index>(g.kernel_size));
  im2col_kernel<Index><<<blocks_for(n), kThreads, 0, stream>>>(
      cols.data_ptr(), x.data_ptr(), g, xs, n, by_row_length, by_out_width, by_out_height, by_k);
}

template <typename Index>
void launch_col2im(const Tensor& grad_x, const Tensor& grad_cols, const Conv2dGeometry& g,
                   std::int64_t n, StreamHandle stream) {
  const Divider<Index> by_width(static_cast<Index>(g.width));
  const Divider<Index> by_height(static_cast<Index>(g.height));
  const Divider<Index> by_channels(static_cast<Index>(g.channels));
  const Divider<Index> by_stride(static_cast<Index>(g.stride));
  col2im_kernel<Index><<<blocks_for(n), kThreads, 0, stream>>>(
      grad_x.data_ptr(), grad_cols.data_ptr(), g, n, by_width, by_height, by_channels, by_stride);
}

}  // namespace

void im2col(const Tensor& cols, const Tensor& x, const Conv2dGeometry& geometry,
            StreamHandle stream) {
  const std::int64_t n = cols.numel();
  if (n == 0) return;
  DeviceGuard guard(cols.device().index());
  const Strides4 xs{x.stride(0), x.stride(1), x.stride(2), x.stride(3)};
  // The largest element offset read from x; with it and n below 2^31, every index fits in int32.
  std::int64_t max_x_offset = 0;
  for (std::int64_t d = 0; d < 4; ++d) max_x_offset += (x.size(d) - 1) * x.stride(d);
  constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();
  if (n <= kInt32Max && max_x_offset <= kInt32Max) {
    launch_im2col<std::int32_t>(cols, x, geometry, xs, n, stream);
  } else {
    launch_im2col<std::int64_t>(cols, x, geometry, xs, n, stream);
  }
  FG_CUDA_KERNEL_CHECK();
}

void col2im(const Tensor& grad_x, const Tensor& grad_cols, const Conv2dGeometry& geometry,
            StreamHandle stream) {
  const std::int64_t n = grad_x.numel();
  if (n == 0) return;
  DeviceGuard guard(grad_x.device().index());
  // Both tensors are contiguous, so their largest index is numel() - 1.
  constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();
  if (n <= kInt32Max && grad_cols.numel() <= kInt32Max) {
    launch_col2im<std::int32_t>(grad_x, grad_cols, geometry, n, stream);
  } else {
    launch_col2im<std::int64_t>(grad_x, grad_cols, geometry, n, stream);
  }
  FG_CUDA_KERNEL_CHECK();
}

}  // namespace flashgrad::cuda::detail
