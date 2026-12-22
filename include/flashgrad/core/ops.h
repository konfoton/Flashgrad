#pragma once

#include <cstdint>

#include "flashgrad/core/tensor.h"

// Tensor math ops. Every op runs as a CUDA kernel: inputs must be CUDA tensors (all on the
// same device) and the result is a new contiguous float32 tensor on that device. Inputs may
// have any strides (views, transposes, expanded dims) and at most 8 dimensions.
namespace flashgrad {

// ---- Elementwise unary ----------------------------------------------------------------
Tensor neg(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor sigmoid(const Tensor& a);  // numerically stable for large |x|
Tensor reciprocal(const Tensor& a);

// ---- Elementwise binary (operands broadcast, NumPy rules) -----------------------------
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor maximum(const Tensor& a, const Tensor& b);
// Comparisons: 1.0 where true, 0.0 where false. Not differentiable: the results never
// require grad, so they can serve as masks.
Tensor lt(const Tensor& a, const Tensor& b);
Tensor eq(const Tensor& a, const Tensor& b);

// ---- Reductions over one dimension ----------------------------------------------------
// Accumulated in float32. The reduced dimension is removed unless `keepdim` is true.
// Over an empty dimension sum gives 0 and prod gives 1; max throws. max propagates NaN.
Tensor sum(const Tensor& a, std::int64_t dim, bool keepdim = false);
Tensor prod(const Tensor& a, std::int64_t dim, bool keepdim = false);
Tensor max(const Tensor& a, std::int64_t dim, bool keepdim = false);
// sum / size of the dimension; an empty dimension gives NaN.
Tensor mean(const Tensor& a, std::int64_t dim, bool keepdim = false);

// ---- Reductions over all elements -----------------------------------------------------
// 0-dim results, accumulated in float32. An empty tensor sums to 0; its mean is NaN.
Tensor sum(const Tensor& a);
Tensor mean(const Tensor& a);

// Sums `a` down to `shape`, the inverse of broadcasting: `shape` must broadcast to
// a.shape(). Leading dims are summed away and dims of size 1 in `shape` are summed with
// keepdim, e.g. [4, 2, 3] -> [2, 1]. Returns `a` itself when the shapes are equal.
Tensor unbroadcast(const Tensor& a, const Shape& shape);

// ---- Softmax -------------------------------------------------------------------------
// log(softmax(a)) along `dim`, computed as (a - max) - log(sum(exp(a - max))) so large
// inputs don't overflow. A NaN in a row makes the whole row NaN.
Tensor log_softmax(const Tensor& a, std::int64_t dim);

// ---- Normalization -------------------------------------------------------------------
// Layer normalization over the last dimension (d = x.size(-1)), like
// torch.nn.functional.layer_norm(x, [d], weight, bias, eps):
//   out = (x - mean) / sqrt(var + eps) * weight + bias
// with the mean and the biased variance of each row along the last dimension. `weight` and
// `bias` are [d], or undefined (Tensor()) for no scale / no shift. One fused kernel forward
// and backward; differentiable in x, weight and bias. To normalize over several trailing
// dims, reshape them into one first.
Tensor layer_norm(const Tensor& x, const Tensor& weight = Tensor(), const Tensor& bias = Tensor(),
                  float eps = 1e-5f);

// RMSNorm over the last dimension: x / sqrt(mean(x^2) + eps) * weight, with `weight` of shape
// [x.size(-1)] (as in LLaMA). The mean of squares is accumulated in float32.
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);

// ---- Matrix multiplication -----------------------------------------------------------
// Matrix product with the cases of torch.matmul; accumulated in float32:
//   [M, K] @ [K, N] -> [M, N]
//   vectors: [K] @ [K] -> [] (dot product), [K] @ [K, N] -> [N], [M, K] @ [K] -> [M]
//   [..., M, K] @ [K, N] -> [..., M, N]   one 2-D matmul over all rows (e.g. Linear on [B, S, C])
//   [..., M, K] @ [..., K, N] -> [..., M, N]   batch dims broadcast, one bmm; a vector `a` or
//                                              `b` is treated as above
// Inputs may be strided views; ones that aren't contiguous with rows a multiple of 4 floats
// long are first copied into a zero-padded buffer, and batch dims that can't be merged into one
// are copied too.
Tensor matmul(const Tensor& a, const Tensor& b);

// ---- Batched matrix multiplication -----------------------------------------------------------
// Batched product: out[i] = a[i] @ b[i] for a [B, M, K] and b [B, K, N], giving [B, M, N]; one
// kernel launch for the whole batch.
Tensor bmm(const Tensor& a, const Tensor& b);

// ---- Attention -------------------------------------------------------------------------
// softmax(query @ key^T / sqrt(D)) @ value:
//   query [..., L, D], key and value [..., S, D] -> [..., L, D]
// with equal leading dims (batch, heads). With `is_causal`, query i attends only to the keys
// j <= i. Differentiable in all three inputs.
//
// For D = 32 and D = 64 with L = S this is one FlashAttention-2 kernel forward and one backward
// (plus a row reduction): the [L, S] scores live only in shared memory, tile by tile, so memory
// grows with L instead of L * S. Inputs that aren't contiguous are copied first. Other sizes are
// composed of matmul and softmax, which store the scores and, with `is_causal`, build an [L, S]
// mask on the host in every call.
Tensor scaled_dot_product_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                                    bool is_causal = false);

// ---- Indexing ------------------------------------------------------------------------
// Looks up rows of `weight` [num_embeddings, embedding_dim]: the result has shape
// indices.shape + [embedding_dim], and result[..., :] = weight[indices[...], :].
// `indices` holds row numbers stored as floats (every tensor is float32; integers up to
// 2^24 are exact) and may have any shape, including 0-dim, and any strides. An index that
// isn't an integer in [0, num_embeddings) isn't checked (that would need a copy to the
// host): its row comes out as NaN and gets no gradient. Differentiable in `weight` only;
// the gradient sums the output gradients of every lookup of a row.
Tensor embedding(const Tensor& weight, const Tensor& indices);

// ---- Convolution ----------------------------------------------------------------------
// Unfolds the sliding kernel_size x kernel_size windows of x [B, C, H, W] into rows, which
// turns a convolution into one matmul ("im2col"). With `padding` zeros on every side and a
// step of `stride`, the windows sit at OH x OW positions,
//
//   OH = (H + 2 * padding - kernel_size) / stride + 1,   OW = (W + 2 * padding - ...) alike,
//
// and the result is [B * OH * OW, C * kernel_size * kernel_size]: row (b, i, j) is the window
// of image b at output position (i, j), and its column (c, ki, kj) holds
//
//   x[b, c, i * stride - padding + ki, j * stride - padding + kj]   (0 in the padding).
//
// The columns are in the order of a conv weight w [O, C, k, k] viewed as [O, C * k * k], so
// a convolution is matmul(im2col(x, k, stride, padding), w.view({O, -1}).t()). x may have any
// strides. Differentiable in x: a pixel's gradient is the sum of the gradients of all its
// copies in the windows (col2im).
Tensor im2col(const Tensor& x, std::int64_t kernel_size, std::int64_t stride = 1,
              std::int64_t padding = 0);

// ---- Operators ------------------------------------------------------------------------
// Shorthands for the arithmetic ops. A scalar operand becomes a 0-dim tensor on the other
// operand's device and broadcasts.
Tensor operator-(const Tensor& a);
Tensor operator+(const Tensor& a, const Tensor& b);
Tensor operator-(const Tensor& a, const Tensor& b);
Tensor operator*(const Tensor& a, const Tensor& b);
Tensor operator/(const Tensor& a, const Tensor& b);
Tensor operator+(const Tensor& a, float s);
Tensor operator-(const Tensor& a, float s);
Tensor operator*(const Tensor& a, float s);
Tensor operator/(const Tensor& a, float s);
Tensor operator+(float s, const Tensor& a);
Tensor operator-(float s, const Tensor& a);
Tensor operator*(float s, const Tensor& a);
Tensor operator/(float s, const Tensor& a);

}  // namespace flashgrad
