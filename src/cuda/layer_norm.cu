#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "cuda/block_reduce.cuh"
#include "cuda/indexing.cuh"
#include "cuda/memory.h"
#include "cuda/ops.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/cuda/check.h"

// Layer normalization over the last dimension, forward and backward.
//
// Forward: one block per row, three passes over the row: the mean, the variance as the mean
// of (x - mean)^2 (two passes, not E[x^2] - mean^2, which cancels badly when |mean| >> std),
// then out = (x - mean) * rstd * weight + bias. The row's mean and rstd = 1 / sqrt(var + eps)
// are saved for the backward pass.
//
// Backward, with xhat = (x - mean) * rstd and dxhat = g * weight:
//   dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))   one block per row
//   dweight = sum over rows of g * xhat, dbias = sum over rows of g
// The parameter gradients are column sums. One thread per column adds up a strided subset of
// the rows (blockIdx.y picks the subset) into a [chunks, d] buffer, which the reduce kernel
// then sums down to [d]. Two stages with no atomics, so the result is deterministic.
namespace flashgrad::cuda::detail {

namespace {

constexpr std::uint32_t kColumnThreads = 256;
// Row subsets for the parameter gradients: enough blocks to fill the GPU when d is small
// (GPT: d = 768 gives 3 x 128 blocks), little extra memory for the partial sums.
constexpr std::int64_t kParamChunks = 128;

// calc covers the rows shape (size 1 in the last dim) with the strides of x, so it yields the
// start of row r in x. out is contiguous [n_rows, d]; weight and bias may be null (ones and
// zeros).
__global__ void layer_norm_kernel(float* __restrict__ out, float* __restrict__ mean_out,
                                  float* __restrict__ rstd_out, const float* __restrict__ x,
                                  const float* __restrict__ weight, const float* __restrict__ bias,
                                  OffsetCalc<1> calc, std::int64_t n_rows, std::int64_t d,
                                  std::int64_t x_stride, std::int64_t w_stride,
                                  std::int64_t b_stride, float eps) {
  extern __shared__ float warp_partials[];
  const float inv_d = 1.0f / static_cast<float>(d);

  for (std::int64_t r = blockIdx.x; r < n_rows; r += gridDim.x) {
    std::int64_t off[1];
    calc.offsets(r, off);
    const float* xr = x + off[0];
    float* y = out + r * d;

    float sum = 0.0f;
    for (std::int64_t i = threadIdx.x; i < d; i += blockDim.x) sum += xr[i * x_stride];
    const float mean = block_reduce(SumFn{}, sum, warp_partials) * inv_d;

    float sq = 0.0f;
    for (std::int64_t i = threadIdx.x; i < d; i += blockDim.x) {
      const float c = xr[i * x_stride] - mean;
      sq += c * c;
    }
    const float rstd = rsqrtf(block_reduce(SumFn{}, sq, warp_partials) * inv_d + eps);

    if (threadIdx.x == 0) {
      mean_out[r] = mean;
      rstd_out[r] = rstd;
    }
    for (std::int64_t i = threadIdx.x; i < d; i += blockDim.x) {
      float v = (xr[i * x_stride] - mean) * rstd;
      if (weight != nullptr) v *= weight[i * w_stride];
      if (bias != nullptr) v += bias[i * b_stride];
      y[i] = v;
    }
  }
}

// dx for contiguous g and x [n_rows, d]; weight may be null (ones).
__global__ void layer_norm_backward_input_kernel(
    float* __restrict__ dx, const float* __restrict__ g, const float* __restrict__ x,
    const float* __restrict__ mean, const float* __restrict__ rstd,
    const float* __restrict__ weight, std::int64_t n_rows, std::int64_t d, std::int64_t w_stride) {
  extern __shared__ float warp_partials[];
  const float inv_d = 1.0f / static_cast<float>(d);

  for (std::int64_t r = blockIdx.x; r < n_rows; r += gridDim.x) {
    const float* gr = g + r * d;
    const float* xr = x + r * d;
    float* dxr = dx + r * d;
    const float mu = mean[r];
    const float rs = rstd[r];

    float sum_dxhat = 0.0f, sum_dxhat_xhat = 0.0f;
    for (std::int64_t i = threadIdx.x; i < d; i += blockDim.x) {
      const float dxhat = weight != nullptr ? gr[i] * weight[i * w_stride] : gr[i];
      sum_dxhat += dxhat;
      sum_dxhat_xhat += dxhat * (xr[i] - mu) * rs;
    }
    const float mean_dxhat = block_reduce(SumFn{}, sum_dxhat, warp_partials) * inv_d;
    const float mean_dxhat_xhat = block_reduce(SumFn{}, sum_dxhat_xhat, warp_partials) * inv_d;

    for (std::int64_t i = threadIdx.x; i < d; i += blockDim.x) {
      const float dxhat = weight != nullptr ? gr[i] * weight[i * w_stride] : gr[i];
      const float xhat = (xr[i] - mu) * rs;
      dxr[i] = rs * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat);
    }
  }
}

// partial_w[c, j] = sum of g[r, j] * xhat[r, j] and partial_b[c, j] = sum of g[r, j] over the
// rows r = c, c + chunks, c + 2 * chunks, ..., where c = blockIdx.y and chunks = gridDim.y.
// Either output may be null. g and x are contiguous [n_rows, d], so consecutive threads read
// consecutive floats of a row.
__global__ void layer_norm_backward_params_kernel(
    float* __restrict__ partial_w, float* __restrict__ partial_b, const float* __restrict__ g,
    const float* __restrict__ x, const float* __restrict__ mean, const float* __restrict__ rstd,
    std::int64_t n_rows, std::int64_t d) {
  const std::int64_t col_stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < d;
       j += col_stride) {
    float sum_w = 0.0f, sum_b = 0.0f;
    for (std::int64_t r = blockIdx.y; r < n_rows; r += gridDim.y) {
      const float gv = g[r * d + j];
      sum_b += gv;
      sum_w += gv * (x[r * d + j] - mean[r]) * rstd[r];
    }
    const std::int64_t at = static_cast<std::int64_t>(blockIdx.y) * d + j;
    if (partial_w != nullptr) partial_w[at] = sum_w;
    if (partial_b != nullptr) partial_b[at] = sum_b;
  }
}

const float* data_or_null(const Tensor& t) { return t.defined() ? t.data_ptr() : nullptr; }
std::int64_t stride_or_zero(const Tensor& t) { return t.defined() ? t.stride(0) : 0; }

}  // namespace

void layer_norm(const Tensor& out, const Tensor& mean, const Tensor& rstd, const Tensor& x,
                const Tensor& weight, const Tensor& bias, float eps, StreamHandle stream) {
  if (out.numel() == 0) return;  // no rows, or rows of length 0
  DeviceGuard guard(out.device().index());
  const std::int64_t last = x.dim() - 1;
  const std::int64_t d = x.size(last);
  const std::int64_t n_rows = mean.numel();
  Shape rows = x.shape();
  rows[last] = 1;
  const std::uint32_t thread_count = row_block_threads(d);
  const std::uint32_t shm_bytes = thread_count / kWarpSize * sizeof(float);
  const auto num_blocks = static_cast<std::uint32_t>(std::min(n_rows, kMaxBlocks));
  const auto calc = make_offset_calc<1>(rows, {&x.strides()});
  layer_norm_kernel<<<num_blocks, thread_count, shm_bytes, stream>>>(
      out.data_ptr(), mean.data_ptr(), rstd.data_ptr(), x.data_ptr(), data_or_null(weight),
      data_or_null(bias), calc, n_rows, d, x.stride(last), stride_or_zero(weight),
      stride_or_zero(bias), eps);
  FG_CUDA_KERNEL_CHECK();
}

void layer_norm_backward(const Tensor& grad_x, const Tensor& grad_weight, const Tensor& grad_bias,
                         const Tensor& grad, const Tensor& x, const Tensor& mean,
                         const Tensor& rstd, const Tensor& weight, StreamHandle stream) {
  const std::int64_t d = x.size(x.dim() - 1);
  const std::int64_t n_rows = mean.numel();
  if (d == 0) return;  // every gradient is empty
  DeviceGuard guard(x.device().index());

  if (grad_x.defined() && n_rows > 0) {
    const std::uint32_t thread_count = row_block_threads(d);
    const std::uint32_t shm_bytes = thread_count / kWarpSize * sizeof(float);
    const auto num_blocks = static_cast<std::uint32_t>(std::min(n_rows, kMaxBlocks));
    layer_norm_backward_input_kernel<<<num_blocks, thread_count, shm_bytes, stream>>>(
        grad_x.data_ptr(), grad.data_ptr(), x.data_ptr(), mean.data_ptr(), rstd.data_ptr(),
        data_or_null(weight), n_rows, d, stride_or_zero(weight));
    FG_CUDA_KERNEL_CHECK();
  }

  if (!grad_weight.defined() && !grad_bias.defined()) return;
  if (n_rows == 0) {  // sums over no rows
    if (grad_weight.defined()) fill(grad_weight, 0.0f, stream);
    if (grad_bias.defined()) fill(grad_bias, 0.0f, stream);
    return;
  }
  const std::int64_t chunks = std::min(n_rows, kParamChunks);
  const Tensor partial_w = grad_weight.defined() ? empty({chunks, d}, x.options()) : Tensor();
  const Tensor partial_b = grad_bias.defined() ? empty({chunks, d}, x.options()) : Tensor();
  const auto col_blocks =
      static_cast<std::uint32_t>(std::min((d + kColumnThreads - 1) / kColumnThreads, kMaxBlocks));
  const dim3 grid(col_blocks, static_cast<std::uint32_t>(chunks));
  layer_norm_backward_params_kernel<<<grid, kColumnThreads, 0, stream>>>(
      partial_w.defined() ? partial_w.data_ptr() : nullptr,
      partial_b.defined() ? partial_b.data_ptr() : nullptr, grad.data_ptr(), x.data_ptr(),
      mean.data_ptr(), rstd.data_ptr(), n_rows, d);
  FG_CUDA_KERNEL_CHECK();
  if (grad_weight.defined()) reduce(ReduceOp::Sum, grad_weight.view({1, d}), partial_w, 0, stream);
  if (grad_bias.defined()) reduce(ReduceOp::Sum, grad_bias.view({1, d}), partial_b, 0, stream);
}

}  // namespace flashgrad::cuda::detail
