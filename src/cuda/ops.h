#pragma once

#include <cstdint>
#include <vector>

#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/stream.h"

// Kernel launchers behind the public ops. Kept free of CUDA headers like cuda/memory.h.
//
// Preconditions: every tensor is a float32 CUDA tensor
// on the same device with at most kMaxDims dimensions; `out` is freshly allocated, so it does
// not overlap any input. Inputs may have any strides, including 0 for expanded dims.
//
// Every launcher queues its work on `stream`, which must be the calling thread's current stream
// of the tensors' device (current_stream_of): temporaries allocated inside are cached under the
// current stream.
namespace flashgrad::cuda::detail {

// The calling thread's current stream on the device of the CUDA tensor `t`.
inline StreamHandle current_stream_of(const Tensor& t) {
  return current_stream(t.device().index()).handle();
}

inline constexpr std::int64_t kMaxDims = 8;
inline constexpr std::int64_t kMaxBlocks = 0x7fffffff;

enum class UnaryOp { Identity, Neg, Relu, Exp, Log, Sigmoid, Reciprocal };  // Identity copies
enum class BinaryOp { Add, Sub, Mul, Div, Maximum, Lt, Eq };
enum class ReduceOp { Sum, Prod, Max };

// Sets every element of `out` to `value`. Unlike the other launchers, `out` may be any
// existing tensor or view, including one with expanded (stride 0) dims, and may have more
// than kMaxDims dimensions if it is contiguous.
void fill(const Tensor& out, float value, StreamHandle stream);

// out[i] = float(start + i * step) for a contiguous 1-D `out`, computed in double as the CPU
// arange does (without fused multiply-add), so both give the same floats. The values are kernel
// arguments: no host -> device copy, and the host doesn't wait.
void arange(const Tensor& out, double start, double step, StreamHandle stream);

// out = a, element by element; `a` has the shape of `out` (broadcast beforehand with expand).
// `out` may be any existing view whose elements don't overlap each other or `a`.
void copy(const Tensor& out, const Tensor& a, StreamHandle stream);

// out = op(a); `a` has the shape of `out`.
void unary(UnaryOp op, const Tensor& out, const Tensor& a, StreamHandle stream);

// out = op(a, b); `a` and `b` have the shape of `out` (broadcast beforehand with expand).
void binary(BinaryOp op, const Tensor& out, const Tensor& a, const Tensor& b,
            StreamHandle stream);

// Reduces `a` along `dim` into `out`, which has the shape of `a` with size 1 at `dim`.
void reduce(ReduceOp op, const Tensor& out, const Tensor& a, std::int64_t dim,
            StreamHandle stream);

// Reduces all elements of `a` into the 0-dim `out`; an empty `a` gives the op's identity.
void reduce_all(ReduceOp op, const Tensor& out, const Tensor& a, StreamHandle stream);

// out = a @ b for 2-D `a` [M, K] and `b` [K, N]; `out` is [M, N]. K may be 0 (out is zeroed).
void matmul(const Tensor& out, const Tensor& a, const Tensor& b, StreamHandle stream);

// out[i] = a[i] @ b[i] for `a` [B, M, K] and `b` [B, K, N]; `out` is contiguous [B, M, N].
// A batch dimension of stride 0 (expanded) is read as one shared matrix.
void bmm(const Tensor& out, const Tensor& a, const Tensor& b, StreamHandle stream);

// out = log_softmax(a) along `dim`; `out` has the shape of `a`.
void log_softmax(const Tensor& out, const Tensor& a, std::int64_t dim, StreamHandle stream);

// Layer norm over the last dimension of `x` (any strides), d = x.size(-1):
//   out = (x - mean) * rstd * weight + bias,  rstd = 1 / sqrt(var + eps)  (biased variance)
// per row. `out` is contiguous with the shape of `x`; `mean` and `rstd` are contiguous with one
// element per row and receive the row statistics for layer_norm_backward. `weight` and `bias`
// are 1-D [d] with any stride, or undefined for ones / zeros.
void layer_norm(const Tensor& out, const Tensor& mean, const Tensor& rstd, const Tensor& x,
                const Tensor& weight, const Tensor& bias, float eps, StreamHandle stream);

// Gradients of layer_norm from the output gradient `grad`. `grad` and `x` are contiguous with
// the same shape; `mean`, `rstd` and `weight` are as passed to layer_norm. Each output is
// computed only when defined: `grad_x` contiguous with the shape of `x`, `grad_weight` and
// `grad_bias` contiguous [d].
void layer_norm_backward(const Tensor& grad_x, const Tensor& grad_weight, const Tensor& grad_bias,
                         const Tensor& grad, const Tensor& x, const Tensor& mean,
                         const Tensor& rstd, const Tensor& weight, StreamHandle stream);

// out = x * rsqrt(mean(x^2) + eps) * weight over the last dimension. `out` and `x` are
// contiguous with the same shape, `weight` is contiguous.
void rms_norm(const Tensor& out, const Tensor& x, const Tensor& weight, float eps,
              StreamHandle stream);
// Gradients of rms_norm for the output gradient `grad` (contiguous, shape of x): grad_x
// (contiguous, shape of x) and grad_weight (contiguous); pass an undefined
// Tensor for one that isn't needed.
void rms_norm_backward(const Tensor& grad_x, const Tensor& grad_weight, const Tensor& grad,
                       const Tensor& x, const Tensor& weight, float eps, StreamHandle stream);

// out[..., :] = weight[indices[...], :] for `weight` [rows, dim] (any strides) and `indices`
// of any shape and strides holding row numbers as floats; `out` is contiguous with shape
// indices.shape + [dim]. An index that isn't an integer in [0, rows) gives a row of NaN.
void embedding(const Tensor& out, const Tensor& weight, const Tensor& indices,
               StreamHandle stream);

// Zeroes the contiguous `grad_weight` [rows, dim], then adds each row of the contiguous
// `grad` (indices.shape + [dim]) into the row of grad_weight that its index names.
// Invalid indices are skipped.
void embedding_backward(const Tensor& grad_weight, const Tensor& grad, const Tensor& indices,
                        StreamHandle stream);

// Whether the FlashAttention kernels are instantiated for this head dimension.
inline constexpr bool has_flash_attention(std::int64_t head_dim) {
  return head_dim == 32 || head_dim == 64;
}

// out = softmax(q @ k^T / sqrt(d)) @ v per matrix, without storing the scores (FlashAttention-2).
// Every tensor is contiguous, 16-byte aligned and [B, H, L, d] with has_flash_attention(d),
// except `logsumexp` [B, H, L], which is saved for the backward. With `causal`, query i sees
// only the keys j <= i.
void flash_attention(const Tensor& out, const Tensor& logsumexp, const Tensor& q, const Tensor& k,
                     const Tensor& v, bool causal, StreamHandle stream);

// Gradients of flash_attention for the output gradient `grad`, with the same requirements; `out`
// and `logsumexp` are as written by the forward.
void flash_attention_backward(const Tensor& grad_q, const Tensor& grad_k, const Tensor& grad_v,
                              const Tensor& grad, const Tensor& q, const Tensor& k,
                              const Tensor& v, const Tensor& out, const Tensor& logsumexp,
                              bool causal, StreamHandle stream);

// One parameter and its state for adam_step; all four have the same shape, are contiguous and
// don't overlap each other. `param`, `exp_avg` and `exp_avg_sq` are updated in place.
struct AdamTensors {
  Tensor param;
  Tensor grad;
  Tensor exp_avg;     // first moment m
  Tensor exp_avg_sq;  // second moment v
};

// Hyperparameters of one Adam step (see optim/adam.h); `step` is t >= 1, for bias correction.
struct AdamStep {
  float lr;
  float beta1;
  float beta2;
  float eps;
  float weight_decay;
  bool decoupled_weight_decay;
  std::int64_t step;
};

// One fused Adam / AdamW step over every tensor set: reads p, g, m, v once and writes p, m, v
// once, in one kernel launch per 64 tensor sets (multi-tensor apply) instead of a dozen
// elementwise kernels per parameter. Empty tensors are skipped.
void adam_step(const std::vector<AdamTensors>& tensors, const AdamStep& step,
               StreamHandle stream);

// Window geometry of a convolution (see im2col in flashgrad/core/ops.h).
struct Conv2dGeometry {
  std::int64_t batch;     // input x [batch, channels, height, width]
  std::int64_t channels;
  std::int64_t height;
  std::int64_t width;
  std::int64_t kernel_size;
  std::int64_t stride;
  std::int64_t padding;
  std::int64_t out_height;  // (height + 2 * padding - kernel_size) / stride + 1
  std::int64_t out_width;
};

// cols [B * OH * OW, C * k * k] (contiguous) = the windows of x [B, C, H, W] (any strides),
// with 0 for the positions in the padding.
void im2col(const Tensor& cols, const Tensor& x, const Conv2dGeometry& geometry,
            StreamHandle stream);

// The backward of im2col: each pixel of the contiguous grad_x [B, C, H, W] becomes the sum of
// the entries of the contiguous grad_cols [B * OH * OW, C * k * k] that im2col copied from it
// (0 for a pixel in no window).
void col2im(const Tensor& grad_x, const Tensor& grad_cols, const Conv2dGeometry& geometry,
            StreamHandle stream);

}  // namespace flashgrad::cuda::detail
