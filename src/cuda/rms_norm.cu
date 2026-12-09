#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "cuda/memory.h"
#include "cuda/ops.h"
#include "flashgrad/core/error.h"
#include "flashgrad/cuda/check.h"

// RMSNorm over the rows of a contiguous [rows, d] tensor:
//   out = x * rsqrt(mean(x^2) + eps) * weight
// Two kernels, picked by row length:
// - d <= kMaxWarpRow: one warp per row. Short rows leave most of a large block idle, and a
//   warp reduces with shuffles alone (no shared memory, no __syncthreads). Up to 10x faster
//   than a 16-warp block for d <= 256.
// - longer rows: one block of 16 warps per row, which keeps the row in L1 for the second
//   pass; with a warp per row many rows compete for L1, and long rows get up to 1.45x slower.
namespace flashgrad::cuda::detail {

namespace {

// Forward
template <int WARPS_PER_BLOCK>
__global__ void rmsnorm_kernel_fp32(float* __restrict__ xout, const float* __restrict__ x,
                                    const float* __restrict__ weight, int d, float eps,
                                    bool vectorized) {
  extern __shared__ unsigned char shm[];
  float *warp_sums_shm = (float*)shm;

  // one block per row
  x += static_cast<std::int64_t>(blockIdx.x) * d;
  xout += static_cast<std::int64_t>(blockIdx.x) * d;

  int tid = threadIdx.x;
  int warp_id = threadIdx.x / 32;
  int lane_id = threadIdx.x % 32;

  float val = 0.0f;
  // float4 loads need 16-byte aligned rows; otherwise everything goes through the scalar loop
  const int d4 = vectorized ? d / 4 : 0;
  const float4 *x_f4 = reinterpret_cast<const float4*>(x);
  for (int i = tid; i < d4; i += blockDim.x) {
    float4 val4 = x_f4[i];
    val += (val4.x * val4.x +
            val4.y * val4.y +
            val4.z * val4.z +
            val4.w * val4.w);
  }
  // the elements after the last whole float4
  for (int i = d4 * 4 + tid; i < d; i += blockDim.x) {
    val += x[i] * x[i];
  }

#pragma unroll 4
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  // lane's 0 has correct sum for all warps

  if (lane_id == 0) warp_sums_shm[warp_id] = val;
  __syncthreads();

  val = (tid < WARPS_PER_BLOCK) ? warp_sums_shm[tid] : 0.0f;
  if (tid < 32) {
#pragma unroll 4
    for (int offset = 16; offset > 0; offset >>= 1) {
      val += __shfl_down_sync(0xffffffff, val, offset);
    }
  }

  //tid = 0 now has correct sum
  if (tid == 0) {
    warp_sums_shm[0] = rsqrtf((val / d) + eps);
  }
  __syncthreads();

  float rms = warp_sums_shm[0];
  for (int i = tid; i < d; i += blockDim.x) {
    xout[i] = x[i] * rms * weight[i];
  }
}

// One warp per row, kRowsPerWarpBlock rows per block. With `vectorized`, x, out and weight
// are 16-byte aligned and d is a multiple of 4.
__global__ void rms_norm_warp_kernel(float* __restrict__ out, const float* __restrict__ x,
                                     const float* __restrict__ weight, int d, std::int64_t rows,
                                     float eps, bool vectorized) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;  // the whole warp, so the shuffles below see all 32 lanes
  const int lane = threadIdx.x % 32;
  x += row * d;
  out += row * d;

  const int d4 = vectorized ? d / 4 : 0;
  const auto* x4 = reinterpret_cast<const float4*>(x);
  float sum_sq = 0.0f;
  for (int i = lane; i < d4; i += 32) {
    const float4 v = x4[i];
    sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  for (int i = d4 * 4 + lane; i < d; i += 32) sum_sq += x[i] * x[i];
  // xor: every lane ends up with the total
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
  }
  const float rms = rsqrtf(sum_sq / d + eps);

  auto* out4 = reinterpret_cast<float4*>(out);
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  for (int i = lane; i < d4; i += 32) {
    const float4 v = x4[i];
    const float4 w = w4[i];
    out4[i] = make_float4(v.x * rms * w.x, v.y * rms * w.y, v.z * rms * w.z, v.w * rms * w.w);
  }
  for (int i = d4 * 4 + lane; i < d; i += 32) out[i] = x[i] * rms * weight[i];
}

constexpr int kWarpsPerBlock = 16;
constexpr std::int64_t kMaxWarpRow = 1024;  // longest row for rms_norm_warp_kernel
constexpr int kRowsPerWarpBlock = 8;

bool is_aligned(const float* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

// Backward 
// With r = rsqrt(mean(x^2) + eps) per row:
//   grad_x[i] = r * g[i] * w[i] - x[i] * r^3 * mean(g * w * x)
//   grad_w[i] = sum over rows of g[i] * x[i] * r
// grad_x is per row, like the forward: one pass for both sums, one to write. grad_w is a sum
// over rows, so it's a second kernel over columns (below).

// One warp per row, like rms_norm_warp_kernel. Writes grad_x and/or rstd (r per row, for the
// weight gradient); either may be null. With `vectorized`, x, g, weight and grad_x are
// 16-byte aligned and d is a multiple of 4.
__global__ void rms_norm_backward_warp_kernel(float* __restrict__ grad_x,
                                              float* __restrict__ rstd,
                                              const float* __restrict__ g,
                                              const float* __restrict__ x,
                                              const float* __restrict__ weight, int d,
                                              std::int64_t rows, float eps, bool vectorized) {
  const std::int64_t row =
      static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;  // the whole warp
  const int lane = threadIdx.x % 32;
  x += row * d;
  g += row * d;

  const int d4 = vectorized ? d / 4 : 0;
  const auto* x4 = reinterpret_cast<const float4*>(x);
  const auto* g4 = reinterpret_cast<const float4*>(g);
  const auto* w4 = reinterpret_cast<const float4*>(weight);

  // sums of x^2 and g * w * x over the row
  float sum_sq = 0.0f, sum_gwx = 0.0f;
  for (int i = lane; i < d4; i += 32) {
    const float4 xv = x4[i], gv = g4[i], wv = w4[i];
    sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    sum_gwx +=
        gv.x * wv.x * xv.x + gv.y * wv.y * xv.y + gv.z * wv.z * xv.z + gv.w * wv.w * xv.w;
  }
  for (int i = d4 * 4 + lane; i < d; i += 32) {
    sum_sq += x[i] * x[i];
    sum_gwx += g[i] * weight[i] * x[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    sum_gwx += __shfl_xor_sync(0xffffffff, sum_gwx, offset);
  }
  const float r = rsqrtf(sum_sq / d + eps);
  if (rstd != nullptr && lane == 0) rstd[row] = r;
  if (grad_x == nullptr) return;

  // grad_x = r * g * w - coef * x
  const float coef = r * r * r * (sum_gwx / d);
  grad_x += row * d;
  auto* gx4 = reinterpret_cast<float4*>(grad_x);
  for (int i = lane; i < d4; i += 32) {
    const float4 xv = x4[i], gv = g4[i], wv = w4[i];
    gx4[i] = make_float4(r * gv.x * wv.x - coef * xv.x, r * gv.y * wv.y - coef * xv.y,
                         r * gv.z * wv.z - coef * xv.z, r * gv.w * wv.w - coef * xv.w);
  }
  for (int i = d4 * 4 + lane; i < d; i += 32) grad_x[i] = r * g[i] * weight[i] - coef * x[i];
}

// One block of WARPS_PER_BLOCK warps per row, like rmsnorm_kernel_fp32.
template <int WARPS_PER_BLOCK>
__global__ void rms_norm_backward_block_kernel(float* __restrict__ grad_x,
                                               float* __restrict__ rstd,
                                               const float* __restrict__ g,
                                               const float* __restrict__ x,
                                               const float* __restrict__ weight, int d,
                                               float eps, bool vectorized) {
  __shared__ float2 warp_sums[WARPS_PER_BLOCK];
  __shared__ float row_r, row_coef;
  const std::int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;
  x += row * d;
  g += row * d;

  const int d4 = vectorized ? d / 4 : 0;
  const auto* x4 = reinterpret_cast<const float4*>(x);
  const auto* g4 = reinterpret_cast<const float4*>(g);
  const auto* w4 = reinterpret_cast<const float4*>(weight);

  // sums of x^2 (.x) and g * w * x (.y) over the row
  float2 sums = make_float2(0.0f, 0.0f);
  for (int i = tid; i < d4; i += blockDim.x) {
    const float4 xv = x4[i], gv = g4[i], wv = w4[i];
    sums.x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    sums.y += gv.x * wv.x * xv.x + gv.y * wv.y * xv.y + gv.z * wv.z * xv.z + gv.w * wv.w * xv.w;
  }
  for (int i = d4 * 4 + tid; i < d; i += blockDim.x) {
    sums.x += x[i] * x[i];
    sums.y += g[i] * weight[i] * x[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sums.x += __shfl_down_sync(0xffffffff, sums.x, offset);
    sums.y += __shfl_down_sync(0xffffffff, sums.y, offset);
  }
  if (lane == 0) warp_sums[warp_id] = sums;
  __syncthreads();

  if (tid < 32) {
    sums = tid < WARPS_PER_BLOCK ? warp_sums[tid] : make_float2(0.0f, 0.0f);
    for (int offset = 16; offset > 0; offset >>= 1) {
      sums.x += __shfl_down_sync(0xffffffff, sums.x, offset);
      sums.y += __shfl_down_sync(0xffffffff, sums.y, offset);
    }
    if (tid == 0) {
      const float r = rsqrtf(sums.x / d + eps);
      row_r = r;
      row_coef = r * r * r * (sums.y / d);
      if (rstd != nullptr) rstd[row] = r;
    }
  }
  __syncthreads();
  if (grad_x == nullptr) return;

  // grad_x = r * g * w - coef * x
  const float r = row_r, coef = row_coef;
  grad_x += row * d;
  auto* gx4 = reinterpret_cast<float4*>(grad_x);
  for (int i = tid; i < d4; i += blockDim.x) {
    const float4 xv = x4[i], gv = g4[i], wv = w4[i];
    gx4[i] = make_float4(r * gv.x * wv.x - coef * xv.x, r * gv.y * wv.y - coef * xv.y,
                         r * gv.z * wv.z - coef * xv.z, r * gv.w * wv.w - coef * xv.w);
  }
  for (int i = d4 * 4 + tid; i < d; i += blockDim.x) {
    grad_x[i] = r * g[i] * weight[i] - coef * x[i];
  }
}

// partial[chunk, i] = sum of g[r, i] * x[r, i] * rstd[r] over the rows r of a chunk. The
// grid is 1-D: block b covers chunk b / col_blocks and columns of block b % col_blocks, with
// a thread per column, so a warp reads consecutive floats of a row.
__global__ void rms_norm_weight_grad_kernel(float* __restrict__ partial,
                                            const float* __restrict__ g,
                                            const float* __restrict__ x,
                                            const float* __restrict__ rstd, int d,
                                            std::int64_t rows, std::int64_t rows_per_chunk,
                                            std::int64_t col_blocks) {
  const std::int64_t chunk = blockIdx.x / col_blocks;
  const std::int64_t col = (blockIdx.x % col_blocks) * blockDim.x + threadIdx.x;
  if (col >= d) return;
  const std::int64_t first = chunk * rows_per_chunk;
  const std::int64_t last = first + rows_per_chunk < rows ? first + rows_per_chunk : rows;
  float acc = 0.0f;
  for (std::int64_t r = first; r < last; ++r) acc += g[r * d + col] * x[r * d + col] * rstd[r];
  partial[chunk * d + col] = acc;
}

constexpr int kWeightGradThreads = 256;
constexpr std::int64_t kMinRowsPerChunk = 64;
constexpr std::int64_t kMaxChunks = 65535;  // bounds the partial sums (chunks x d floats)

}  // namespace

void rms_norm(const Tensor& out, const Tensor& x, const Tensor& weight, float eps,
              StreamHandle stream) {
  const std::int64_t d = x.size(x.dim() - 1);
  if (x.numel() == 0) return;
  const std::int64_t rows = x.numel() / d;
  FG_CHECK(d <= std::numeric_limits<int>::max() && rows <= kMaxBlocks,
           "rms_norm: too many rows or a row too long, got ", describe(x));
  DeviceGuard guard(out.device().index());
  if (d <= kMaxWarpRow) {
    const bool vectorized = d % 4 == 0 && is_aligned(x.data_ptr()) &&
                            is_aligned(out.data_ptr()) && is_aligned(weight.data_ptr());
    const std::int64_t blocks = (rows + kRowsPerWarpBlock - 1) / kRowsPerWarpBlock;
    rms_norm_warp_kernel<<<static_cast<std::uint32_t>(blocks), kRowsPerWarpBlock * 32, 0,
                           stream>>>(out.data_ptr(), x.data_ptr(), weight.data_ptr(),
                                     static_cast<int>(d), rows, eps, vectorized);
    FG_CUDA_KERNEL_CHECK();
    return;
  }
  constexpr int kThreads = kWarpsPerBlock * 32;
  constexpr std::size_t kSharedBytes = sizeof(float) * kWarpsPerBlock;
  const bool vectorized = d % 4 == 0 && is_aligned(x.data_ptr());
  rmsnorm_kernel_fp32<kWarpsPerBlock>
      <<<static_cast<std::uint32_t>(rows), kThreads, kSharedBytes, stream>>>(
          out.data_ptr(), x.data_ptr(), weight.data_ptr(), static_cast<int>(d), eps, vectorized);
  FG_CUDA_KERNEL_CHECK();
}

void rms_norm_backward(const Tensor& grad_x, const Tensor& grad_weight, const Tensor& grad,
                       const Tensor& x, const Tensor& weight, float eps, StreamHandle stream) {
  const std::int64_t d = x.size(x.dim() - 1);
  if (x.numel() == 0) {
    if (grad_weight.defined()) grad_weight.fill_(0.0);  // a sum over no rows
    return;
  }
  const std::int64_t rows = x.numel() / d;
  FG_CHECK(d <= std::numeric_limits<int>::max() && rows <= kMaxBlocks,
           "rms_norm backward: too many rows or a row too long, got ", describe(x));
  DeviceGuard guard(x.device().index());

  // r per row, only needed for the weight gradient
  const Tensor rstd = grad_weight.defined() ? empty({rows}, x.options()) : Tensor();
  float* const gx = grad_x.defined() ? grad_x.data_ptr() : nullptr;
  float* const rs = rstd.defined() ? rstd.data_ptr() : nullptr;
  const bool vectorized = d % 4 == 0 && is_aligned(x.data_ptr()) &&
                          is_aligned(grad.data_ptr()) && is_aligned(weight.data_ptr()) &&
                          (gx == nullptr || is_aligned(gx));
  if (d <= kMaxWarpRow) {
    const std::int64_t blocks = (rows + kRowsPerWarpBlock - 1) / kRowsPerWarpBlock;
    rms_norm_backward_warp_kernel<<<static_cast<std::uint32_t>(blocks), kRowsPerWarpBlock * 32,
                                    0, stream>>>(gx, rs, grad.data_ptr(), x.data_ptr(),
                                                 weight.data_ptr(), static_cast<int>(d), rows,
                                                 eps, vectorized);
  } else {
    rms_norm_backward_block_kernel<kWarpsPerBlock>
        <<<static_cast<std::uint32_t>(rows), kWarpsPerBlock * 32, 0, stream>>>(
            gx, rs, grad.data_ptr(), x.data_ptr(), weight.data_ptr(), static_cast<int>(d), eps,
            vectorized);
  }
  FG_CUDA_KERNEL_CHECK();
  if (!grad_weight.defined()) return;

  // Column sums in chunks of rows, then a sum over the chunks.
  const std::int64_t col_blocks = (d + kWeightGradThreads - 1) / kWeightGradThreads;
  const std::int64_t max_chunks = std::min(kMaxChunks, kMaxBlocks / col_blocks);
  const std::int64_t rows_per_chunk =
      std::max(kMinRowsPerChunk, (rows + max_chunks - 1) / max_chunks);
  const std::int64_t chunks = (rows + rows_per_chunk - 1) / rows_per_chunk;
  const Tensor partial = chunks == 1 ? grad_weight.view({1, d}) : empty({chunks, d}, x.options());
  rms_norm_weight_grad_kernel<<<static_cast<std::uint32_t>(chunks * col_blocks),
                                kWeightGradThreads, 0, stream>>>(
      partial.data_ptr(), grad.data_ptr(), x.data_ptr(), rstd.data_ptr(), static_cast<int>(d),
      rows, rows_per_chunk, col_blocks);
  FG_CUDA_KERNEL_CHECK();
  if (chunks > 1) reduce(ReduceOp::Sum, grad_weight.view({1, d}), partial, 0, stream);
}

}  // namespace flashgrad::cuda::detail
