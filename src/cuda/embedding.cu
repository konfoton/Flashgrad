#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "cuda/indexing.cuh"
#include "cuda/memory.h"
#include "cuda/ops.h"
#include "flashgrad/cuda/check.h"

// Embedding lookup (a row gather) and its backward (a row scatter-add).
//
// Both kernels walk the [N, D] output / gradient with one thread per element, so
// consecutive threads touch consecutive floats of one row and the accesses coalesce. The
// index of element i is indices[i / D], read through the strides of `indices` (any view).
namespace flashgrad::cuda::detail {

namespace {

constexpr std::uint32_t kThreads = 256;

// Row of `weight` that the float `value` names, or -1 if it isn't an integer in [0, rows).
// NaN fails every comparison, so it is invalid too.
__device__ __forceinline__ std::int64_t row_index(float value, std::int64_t rows) {
  if (!(value >= 0.0f) || !(value < static_cast<float>(rows)) || value != floorf(value)) {
    return -1;
  }
  return static_cast<std::int64_t>(value);
}

std::uint32_t blocks_for(std::int64_t n) {
  return static_cast<std::uint32_t>(std::min((n + kThreads - 1) / kThreads, kMaxBlocks));
}

// out[n, d] = weight[indices[n], d]; NaN for an invalid index, so a bad lookup can't read out
// of bounds and doesn't go unnoticed.
__global__ void embedding_kernel(float* __restrict__ out, const float* __restrict__ weight,
                                 const float* __restrict__ indices, OffsetCalc<1> index_calc,
                                 std::int64_t n, std::int64_t dim, std::int64_t rows,
                                 std::int64_t w_row_stride, std::int64_t w_col_stride) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const std::int64_t r = i / dim;
    const std::int64_t c = i - r * dim;
    std::int64_t off[1];
    index_calc.offsets(r, off);
    const std::int64_t row = row_index(indices[off[0]], rows);
    out[i] = row < 0 ? __int_as_float(0x7fc00000)
                     : weight[row * w_row_stride + c * w_col_stride];
  }
}

// grad_weight[indices[n], d] += grad[n, d]; grad and grad_weight are contiguous. Rows looked
// up several times get several atomic adds, so the summation order (and the last bits of the
// result) can vary from run to run. Invalid indices are skipped.
__global__ void embedding_backward_kernel(float* __restrict__ grad_weight,
                                          const float* __restrict__ grad,
                                          const float* __restrict__ indices,
                                          OffsetCalc<1> index_calc, std::int64_t n,
                                          std::int64_t dim, std::int64_t rows) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const std::int64_t r = i / dim;
    const std::int64_t c = i - r * dim;
    std::int64_t off[1];
    index_calc.offsets(r, off);
    const std::int64_t row = row_index(indices[off[0]], rows);
    if (row >= 0) atomicAdd(&grad_weight[row * dim + c], grad[i]);
  }
}

}  // namespace

void embedding(const Tensor& out, const Tensor& weight, const Tensor& indices,
               StreamHandle stream) {
  const std::int64_t n = out.numel();
  if (n == 0) return;
  DeviceGuard guard(out.device().index());
  const auto calc = make_offset_calc<1>(indices.shape(), {&indices.strides()});
  embedding_kernel<<<blocks_for(n), kThreads, 0, stream>>>(
      out.data_ptr(), weight.data_ptr(), indices.data_ptr(), calc, n, weight.size(1),
      weight.size(0), weight.stride(0), weight.stride(1));
  FG_CUDA_KERNEL_CHECK();
}

void embedding_backward(const Tensor& grad_weight, const Tensor& grad, const Tensor& indices,
                        StreamHandle stream) {
  fill(grad_weight, 0.0f, stream);
  const std::int64_t n = grad.numel();
  if (n == 0) return;
  DeviceGuard guard(grad_weight.device().index());
  const auto calc = make_offset_calc<1>(indices.shape(), {&indices.strides()});
  embedding_backward_kernel<<<blocks_for(n), kThreads, 0, stream>>>(
      grad_weight.data_ptr(), grad.data_ptr(), indices.data_ptr(), calc, n, grad_weight.size(1),
      grad_weight.size(0));
  FG_CUDA_KERNEL_CHECK();
}

}  // namespace flashgrad::cuda::detail
