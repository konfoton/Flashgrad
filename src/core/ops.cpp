#include "flashgrad/core/ops.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "autograd/function.h"
#include "core/checks.h"
#include "cuda/ops.h"
#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/shape.h"

namespace flashgrad {

namespace {

using autograd::detail::needs_grad;
using autograd::detail::record;
using cuda::detail::BinaryOp;
using cuda::detail::kMaxDims;
using cuda::detail::ReduceOp;
using cuda::detail::UnaryOp;
using Grads = std::vector<Tensor>;

void check_input(const char* op, const Tensor& t) {
  detail::check_defined(op, t);
  FG_CHECK(t.device().is_cuda(), op, ": expected a CUDA tensor (all math runs on the GPU), got ",
           describe(t));
  FG_CHECK(t.dim() <= kMaxDims, op, ": at most ", kMaxDims, " dimensions are supported, got ",
           describe(t));
}

Tensor unary(UnaryOp kind, const char* op, const Tensor& a) {
  check_input(op, a);
  Tensor out = empty(a.shape(), a.options());
  cuda::detail::unary(kind, out, a, cuda::detail::current_stream_of(out));
  return out;
}

Tensor binary(BinaryOp kind, const char* op, const Tensor& a, const Tensor& b) {
  check_input(op, a);
  check_input(op, b);
  FG_CHECK(a.device() == b.device(), op, ": operands are on different devices, got ", describe(a),
           " and ", describe(b));
  const Shape shape = broadcast_shapes(a.shape(), b.shape(), op);
  Tensor out = empty(shape, a.options());
  const NoGradGuard no_grad;  // the expanded operands are internal, not part of the graph
  cuda::detail::binary(kind, out, a.expand(shape), b.expand(shape),
                       cuda::detail::current_stream_of(out));
  return out;
}

Tensor scalar_like(const char* op, const Tensor& like, float s) {
  detail::check_defined(op, like);
  return full({}, s, like.options());
}

Tensor reduce(ReduceOp kind, const char* op, const Tensor& a, std::int64_t dim, bool keepdim) {
  check_input(op, a);
  const std::int64_t d = normalize_dim(dim, a.dim(), op);
  FG_CHECK(kind != ReduceOp::Max || a.size(d) > 0, op, ": cannot reduce over empty dimension ", d,
           " of ", describe(a));
  Shape shape = a.shape();
  shape[d] = 1;
  Tensor out = empty(shape, a.options());
  cuda::detail::reduce(kind, out, a, d, cuda::detail::current_stream_of(out));
  return keepdim ? out : out.squeeze(d);
}

}  // namespace

// Each differentiable op computes its output, then records how to get the inputs' gradients
// from the output's gradient g (see autograd/function.h). Gradients may keep the broadcast
// shape of the output; the engine sums them back to each input's shape.

Tensor neg(const Tensor& a) {
  Tensor out = unary(UnaryOp::Neg, "neg", a);
  if (needs_grad({a})) record(out, "neg", {a}, [](const Tensor& g) { return Grads{-g}; });
  return out;
}

// The gradient passes where a > 0 and is 0 elsewhere, including at a == 0.
Tensor relu(const Tensor& a) {
  Tensor out = unary(UnaryOp::Relu, "relu", a);
  if (needs_grad({a})) {
    record(out, "relu", {a},
           [a = a.detach()](const Tensor& g) { return Grads{g * lt(zeros({}, a.options()), a)}; });
  }
  return out;
}

Tensor exp(const Tensor& a) {
  Tensor out = unary(UnaryOp::Exp, "exp", a);
  if (needs_grad({a})) {
    record(out, "exp", {a}, [out = out.detach()](const Tensor& g) { return Grads{g * out}; });
  }
  return out;
}

Tensor log(const Tensor& a) {
  Tensor out = unary(UnaryOp::Log, "log", a);
  if (needs_grad({a})) {
    record(out, "log", {a}, [a = a.detach()](const Tensor& g) { return Grads{g / a}; });
  }
  return out;
}

// d sigmoid(a) = g * s * (1 - s) with s = sigmoid(a), the saved output.
Tensor sigmoid(const Tensor& a) {
  Tensor out = unary(UnaryOp::Sigmoid, "sigmoid", a);
  if (needs_grad({a})) {
    record(out, "sigmoid", {a},
           [s = out.detach()](const Tensor& g) { return Grads{g * s * (1.0f - s)}; });
  }
  return out;
}

// d (1 / a) = -g / a^2 = -g * out^2.
Tensor reciprocal(const Tensor& a) {
  Tensor out = unary(UnaryOp::Reciprocal, "reciprocal", a);
  if (needs_grad({a})) {
    record(out, "reciprocal", {a},
           [out = out.detach()](const Tensor& g) { return Grads{-(g * out * out)}; });
  }
  return out;
}

Tensor add(const Tensor& a, const Tensor& b) {
  Tensor out = binary(BinaryOp::Add, "add", a, b);
  if (needs_grad({a, b})) {
    record(out, "add", {a, b}, [](const Tensor& g) { return Grads{g, g}; });
  }
  return out;
}

Tensor sub(const Tensor& a, const Tensor& b) {
  Tensor out = binary(BinaryOp::Sub, "sub", a, b);
  if (needs_grad({a, b})) {
    record(out, "sub", {a, b}, [](const Tensor& g) { return Grads{g, -g}; });
  }
  return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
  Tensor out = binary(BinaryOp::Mul, "mul", a, b);
  if (needs_grad({a, b})) {
    record(out, "mul", {a, b},
           [a = a.detach(), b = b.detach(), need_a = a.requires_grad(),
            need_b = b.requires_grad()](const Tensor& g) {
             return Grads{need_a ? g * b : Tensor(), need_b ? g * a : Tensor()};
           });
  }
  return out;
}
// For out = a / b: g / b for a, and -g * a / b^2 = -g * out / b for b.
Tensor div(const Tensor& a, const Tensor& b) {
  Tensor out = binary(BinaryOp::Div, "div", a, b);
  if (needs_grad({a, b})) {
    record(out, "div", {a, b},
           [b = b.detach(), out = out.detach(), need_a = a.requires_grad(),
            need_b = b.requires_grad()](const Tensor& g) {
             return Grads{need_a ? g / b : Tensor(), need_b ? -(g * out) / b : Tensor()};
           });
  }
  return out;
}
// The gradient goes to the larger input; on a tie each input gets half.
Tensor maximum(const Tensor& a, const Tensor& b) {
  Tensor out = binary(BinaryOp::Maximum, "maximum", a, b);
  if (needs_grad({a, b})) {
    record(out, "maximum", {a, b}, [a = a.detach(), b = b.detach()](const Tensor& g) {
      const Tensor half_tie = eq(a, b) * 0.5f;
      return Grads{g * (lt(b, a) + half_tie), g * (lt(a, b) + half_tie)};
    });
  }
  return out;
}
// Comparisons are piecewise constant: their gradient is zero, so they aren't recorded.
Tensor lt(const Tensor& a, const Tensor& b) { return binary(BinaryOp::Lt, "lt", a, b); }
Tensor eq(const Tensor& a, const Tensor& b) { return binary(BinaryOp::Eq, "eq", a, b); }

// Every element of a row contributes once, so the gradient is g broadcast back along `dim`.
Tensor sum(const Tensor& a, std::int64_t dim, bool keepdim) {
  Tensor out = reduce(ReduceOp::Sum, "sum", a, dim, keepdim);
  if (needs_grad({a})) {
    const std::int64_t d = normalize_dim(dim, a.dim(), "sum");
    record(out, "sum", {a}, [shape = a.shape(), d, keepdim](const Tensor& g) {
      return Grads{(keepdim ? g : g.unsqueeze(d)).expand(shape)};
    });
  }
  return out;
}
// The gradient of a row's product for one element is the product of the other elements.
// out / a would divide by zero, so zeros are counted per row instead: with no zero it is
// out / a; with one zero, only the zero element gets a gradient, the product of the rest;
// with more, every gradient is 0.
Tensor prod(const Tensor& a, std::int64_t dim, bool keepdim) {
  Tensor out = reduce(ReduceOp::Prod, "prod", a, dim, keepdim);
  if (needs_grad({a})) {
    const std::int64_t d = normalize_dim(dim, a.dim(), "prod");
    record(out, "prod", {a}, [a = a.detach(), d, keepdim](const Tensor& g) {
      const Tensor zero = zeros({}, a.options());
      const Tensor is_zero = eq(a, zero);
      const Tensor nonzero = a + is_zero;  // zeros replaced by ones
      const Tensor nonzero_prod = prod(nonzero, d, /*keepdim=*/true);
      const Tensor zero_count = sum(is_zero, d, /*keepdim=*/true);
      const Tensor no_zero = eq(zero_count, zero);
      const Tensor one_zero = eq(zero_count, ones({}, a.options()));
      const Tensor others =
          (1.0f - is_zero) * no_zero * nonzero_prod / nonzero + is_zero * one_zero * nonzero_prod;
      return Grads{(keepdim ? g : g.unsqueeze(d)) * others};
    });
  }
  return out;
}
// The gradient goes to the elements equal to the row's max, split evenly between ties.
Tensor max(const Tensor& a, std::int64_t dim, bool keepdim) {
  Tensor out = reduce(ReduceOp::Max, "max", a, dim, keepdim);
  if (needs_grad({a})) {
    const std::int64_t d = normalize_dim(dim, a.dim(), "max");
    record(out, "max", {a}, [a = a.detach(), out = out.detach(), d, keepdim](const Tensor& g) {
      const Tensor is_max = eq(a, keepdim ? out : out.unsqueeze(d));
      const Tensor share = is_max / sum(is_max, d, /*keepdim=*/true);
      return Grads{(keepdim ? g : g.unsqueeze(d)) * share};
    });
  }
  return out;
}

Tensor sum(const Tensor& a) {
  check_input("sum", a);
  Tensor out = empty({}, a.options());
  cuda::detail::reduce_all(ReduceOp::Sum, out, a, cuda::detail::current_stream_of(out));
  if (needs_grad({a})) {
    record(out, "sum", {a},
           [shape = a.shape()](const Tensor& g) { return Grads{g.expand(shape)}; });
  }
  return out;
}

Tensor mean(const Tensor& a) { return sum(a) / static_cast<float>(a.numel()); }

Tensor mean(const Tensor& a, std::int64_t dim, bool keepdim) {
  check_input("mean", a);
  const std::int64_t n = a.size(normalize_dim(dim, a.dim(), "mean"));
  return sum(a, dim, keepdim) / static_cast<float>(n);
}

Tensor unbroadcast(const Tensor& a, const Shape& shape) {
  check_input("unbroadcast", a);
  FG_CHECK(broadcast_shapes(shape, a.shape(), "unbroadcast") == a.shape(),
           "unbroadcast: ", describe(a), " is not a broadcast of shape ", to_string(shape));
  Tensor out = a;
  const auto lead = a.dim() - static_cast<std::int64_t>(shape.size());
  for (std::int64_t d = 0; d < lead; ++d) out = sum(out, 0);
  for (std::size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] == 1 && out.size(static_cast<std::int64_t>(d)) != 1) {
      out = sum(out, static_cast<std::int64_t>(d), /*keepdim=*/true);
    }
  }
  return out;
}

Tensor log_softmax(const Tensor& a, std::int64_t dim) {
  check_input("log_softmax", a);
  const std::int64_t d = normalize_dim(dim, a.dim(), "log_softmax");
  Tensor out = empty(a.shape(), a.options());
  cuda::detail::log_softmax(out, a, d, cuda::detail::current_stream_of(out));
  // With p = softmax(a) = exp(out): d out_i / d a_j = [i == j] - p_j, so the gradient is
  // g - p * sum(g) along the row.
  if (needs_grad({a})) {
    record(out, "log_softmax", {a}, [out = out.detach(), d](const Tensor& g) {
      return Grads{g - exp(out) * sum(g, d, /*keepdim=*/true)};
    });
  }
  return out;
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
  check_input("rms_norm", x);
  check_input("rms_norm", weight);
  FG_CHECK(x.device() == weight.device(), "rms_norm: x and weight are on different devices, got ",
           describe(x), " and ", describe(weight));
  FG_CHECK(x.dim() >= 1, "rms_norm: x needs at least one dimension, got ", describe(x));
  const std::int64_t last = x.dim() - 1;
  FG_CHECK(weight.dim() == 1 && weight.size(0) == x.size(last), "rms_norm: weight must be [",
           x.size(last), "] for ", describe(x), ", got ", describe(weight));
  FG_CHECK(eps >= 0.0f, "rms_norm: eps must be non-negative, got ", eps);
  const Tensor xc = x.contiguous(), wc = weight.contiguous();  // no copy when already contiguous
  Tensor out = empty(x.shape(), x.options());
  cuda::detail::rms_norm(out, xc, wc, eps, cuda::detail::current_stream_of(out));
  // The backward kernels recompute r = rsqrt(mean(x^2) + eps) per row from x.
  if (needs_grad({x, weight})) {
    record(out, "rms_norm", {x, weight},
           [x = xc.detach(), weight = wc.detach(), eps,
            need_x = x.requires_grad(), need_w = weight.requires_grad()](const Tensor& g) {
             const Tensor grad_x = need_x ? empty(x.shape(), x.options()) : Tensor();
             const Tensor grad_w = need_w ? empty(weight.shape(), weight.options()) : Tensor();
             cuda::detail::rms_norm_backward(grad_x, grad_w, g.contiguous(), x, weight, eps,
                                             cuda::detail::current_stream_of(x));
             return Grads{grad_x, grad_w};
           });
  }
  return out;
}

Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
  check_input("layer_norm", x);
  FG_CHECK(x.dim() >= 1, "layer_norm: expected at least one dimension (the normalized one), got ",
           describe(x));
  FG_CHECK(eps >= 0.0f, "layer_norm: eps must be non-negative, got ", eps);
  const std::int64_t d = x.size(-1);
  const auto check_param = [&](const char* name, const Tensor& p) {
    if (!p.defined()) return;
    check_input("layer_norm", p);
    FG_CHECK(p.device() == x.device(), "layer_norm: ", name, " is on a different device, got ",
             describe(p), " for input ", describe(x));
    FG_CHECK(p.dim() == 1 && p.size(0) == d, "layer_norm: ", name, " must be [", d,
             "] to match the last dimension of ", describe(x), ", got ", describe(p));
  };
  check_param("weight", weight);
  check_param("bias", bias);
  std::int64_t rows = 1;  // not numel() / d, which fails for d == 0
  for (std::int64_t i = 0; i + 1 < x.dim(); ++i) rows *= x.size(i);
  Tensor out = empty(x.shape(), x.options());
  Tensor row_mean = empty({rows}, x.options());
  Tensor row_rstd = empty({rows}, x.options());
  cuda::detail::layer_norm(out, row_mean, row_rstd, x, weight, bias, eps,
                           cuda::detail::current_stream_of(out));
  if (needs_grad({x, weight, bias})) {
    // A fused backward kernel instead of a graph of elementwise ops: it reuses the saved row
    // statistics and reads g and x once per pass. Like embedding, it isn't differentiable
    // itself (no double backward).
    const bool has_weight = weight.defined(), has_bias = bias.defined();
    auto backward = [x = x.detach(), weight = has_weight ? weight.detach() : Tensor(), row_mean,
                     row_rstd, need_x = x.requires_grad(),
                     need_weight = has_weight && weight.requires_grad(),
                     need_bias = has_bias && bias.requires_grad(), has_weight, has_bias,
                     d](const Tensor& g) {
      const Tensor grad = g.contiguous();
      const Tensor x_c = x.contiguous();
      const Tensor grad_x = need_x ? empty(x_c.shape(), grad.options()) : Tensor();
      const Tensor grad_weight = need_weight ? empty({d}, grad.options()) : Tensor();
      const Tensor grad_bias = need_bias ? empty({d}, grad.options()) : Tensor();
      cuda::detail::layer_norm_backward(grad_x, grad_weight, grad_bias, grad, x_c, row_mean,
                                        row_rstd, weight, cuda::detail::current_stream_of(grad));
      Grads grads{grad_x};  // one per recorded input, in order
      if (has_weight) grads.push_back(grad_weight);
      if (has_bias) grads.push_back(grad_bias);
      return grads;
    };
    // record takes only defined inputs.
    if (has_weight && has_bias) {
      record(out, "layer_norm", {x, weight, bias}, std::move(backward));
    } else if (has_weight) {
      record(out, "layer_norm", {x, weight}, std::move(backward));
    } else if (has_bias) {
      record(out, "layer_norm", {x, bias}, std::move(backward));
    } else {
      record(out, "layer_norm", {x}, std::move(backward));
    }
  }
  return out;
}

namespace {

// a [M, K] @ b [K, N]: the kernel call and its backward, which every matmul goes through
// unless both sides are batched.
Tensor matmul_2d(const Tensor& a, const Tensor& b) {
  Tensor out = empty({a.size(0), b.size(1)}, a.options());
  cuda::detail::matmul(out, a, b, cuda::detail::current_stream_of(out));
  // For out = a @ b: g @ b^T for a and a^T @ g for b. The transposes are views, which the
  // kernel reads through their strides.
  if (needs_grad({a, b})) {
    record(out, "matmul", {a, b},
           [a = a.detach(), b = b.detach(), need_a = a.requires_grad(),
            need_b = b.requires_grad()](const Tensor& g) {
             return Grads{need_a ? matmul_2d(g, b.t()) : Tensor(),
                          need_b ? matmul_2d(a.t(), g) : Tensor()};
           });
  }
  return out;
}

}  // namespace

// The cases of torch.matmul, built from views around matmul_2d and bmm, so autograd goes
// through the views' own backward functions.
Tensor matmul(const Tensor& a, const Tensor& b) {
  check_input("matmul", a);
  check_input("matmul", b);
  FG_CHECK(a.device() == b.device(), "matmul: operands are on different devices, got ",
           describe(a), " and ", describe(b));
  FG_CHECK(a.dim() >= 1 && b.dim() >= 1, "matmul: operands need at least one dimension, got ",
           describe(a), " and ", describe(b));
  const std::int64_t k = a.size(a.dim() - 1);
  FG_CHECK(k == b.size(b.dim() == 1 ? 0 : b.dim() - 2),
           "matmul: inner dimensions don't match, got ", describe(a), " and ", describe(b));
  // A vector `a` is a row [1, K] and a vector `b` a column [K, 1]; that dimension is removed
  // from the result again.
  const Tensor a_m = a.dim() == 1 ? a.unsqueeze(0) : a;
  const Tensor b_m = b.dim() == 1 ? b.unsqueeze(1) : b;
  const std::int64_t m = a_m.size(a_m.dim() - 2), n = b_m.size(b_m.dim() - 1);

  if (b.dim() <= 2) {
    // [..., M, K] @ [K, N]: all rows of the batch in one 2-D matmul.
    Shape out_shape(a.shape().begin(), a.shape().end() - 1);  // a's shape without K
    if (b.dim() == 2) out_shape.push_back(n);
    std::int64_t rows = 1;  // not numel() / k, which fails for K == 0
    for (std::int64_t d = 0; d + 1 < a_m.dim(); ++d) rows *= a_m.size(d);
    const Tensor out = matmul_2d(a_m.dim() == 2 ? a_m : a_m.reshape({rows, k}), b_m);
    return out.shape() == out_shape ? out : out.view(out_shape);
  }

  // Batched `b`: broadcast the batch dimensions against each other and run one bmm. A side
  // that's broadcast keeps stride 0 where possible, and bmm shares that matrix.
  const Shape batch = broadcast_shapes(Shape(a_m.shape().begin(), a_m.shape().end() - 2),
                                       Shape(b.shape().begin(), b.shape().end() - 2), "matmul");
  std::int64_t count = 1;
  for (const std::int64_t size : batch) count *= size;
  Shape a_full = batch, b_full = batch, out_shape = batch;
  a_full.insert(a_full.end(), {m, k});
  b_full.insert(b_full.end(), {k, n});
  if (a.dim() > 1) out_shape.push_back(m);
  out_shape.push_back(n);
  return bmm(a_m.expand(a_full).reshape({count, m, k}), b.expand(b_full).reshape({count, k, n}))
      .view(out_shape);
}

Tensor bmm(const Tensor& a, const Tensor& b) {
  check_input("bmm", a);
  check_input("bmm", b);
  FG_CHECK(a.device() == b.device(), "bmm: operands are on different devices, got ",
           describe(a), " and ", describe(b));
  FG_CHECK(a.dim() == 3 && b.dim() == 3, "bmm: expected 3-D batches of matrices, got ",
           describe(a), " and ", describe(b));
  FG_CHECK(a.size(0) == b.size(0), "bmm: batch sizes don't match, got ", describe(a), " and ",
           describe(b));
  FG_CHECK(a.size(2) == b.size(1), "bmm: inner dimensions don't match, got ", describe(a),
           " and ", describe(b));
  Tensor out = empty({a.size(0), a.size(1), b.size(2)}, a.options());
  cuda::detail::bmm(out, a, b, cuda::detail::current_stream_of(out));
  // As for matmul, per matrix of the batch.
  if (needs_grad({a, b})) {
    record(out, "bmm", {a, b},
           [a = a.detach(), b = b.detach(), need_a = a.requires_grad(),
            need_b = b.requires_grad()](const Tensor& g) {
             return Grads{need_a ? bmm(g, b.transpose(1, 2)) : Tensor(),
                          need_b ? bmm(a.transpose(1, 2), g) : Tensor()};
           });
  }
  return out;
}

namespace {

// Attention from matmul and softmax, for sizes the FlashAttention kernels don't cover.
// Autograd goes through the ops.
Tensor composed_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
  const std::int64_t len = q.size(-2), kv_len = k.size(-2), last = q.dim() - 1;
  Tensor scores =
      matmul(q, k.transpose(last - 1, last)) / std::sqrt(static_cast<float>(q.size(-1)));
  if (causal) {
    std::vector<float> mask(static_cast<std::size_t>(len * kv_len));
    for (std::int64_t i = 0; i < len; ++i) {
      for (std::int64_t j = i + 1; j < kv_len; ++j) {
        mask[static_cast<std::size_t>(i * kv_len + j)] = -std::numeric_limits<float>::infinity();
      }
    }
    scores = scores + tensor(mask, {len, kv_len}, q.device());
  }
  return matmul(exp(log_softmax(scores, last)), v);
}

// `t` [..., rows, d] as [matrices, 1, rows, d] (4-D stays as it is), contiguous and aligned to
// the kernels' float4 loads; copied only if needed.
Tensor as_heads(const Tensor& t) {
  Tensor heads = t.detach().contiguous();
  if (heads.offset() % 4 != 0) heads = heads.clone();
  if (t.dim() == 4) return heads;
  std::int64_t matrices = 1;
  for (std::int64_t i = 0; i + 2 < t.dim(); ++i) matrices *= t.size(i);
  return heads.view({matrices, 1, t.size(-2), t.size(-1)});
}

}  // namespace

Tensor scaled_dot_product_attention(const Tensor& query, const Tensor& key, const Tensor& value,
                                    bool is_causal) {
  constexpr const char* kOp = "scaled_dot_product_attention";
  check_input(kOp, query);
  check_input(kOp, key);
  check_input(kOp, value);
  FG_CHECK(query.device() == key.device() && query.device() == value.device(), kOp,
           ": inputs are on different devices, got query ", describe(query), ", key ",
           describe(key), ", value ", describe(value));
  FG_CHECK(query.dim() >= 2 && key.dim() == query.dim(), kOp,
           ": expected query [..., L, D] and key [..., S, D] with the same number of dimensions, "
           "got query ",
           describe(query), ", key ", describe(key));
  FG_CHECK(key.shape() == value.shape(), kOp, ": key and value must have the same shape, got ",
           describe(key), " and ", describe(value));
  Shape expected_key = query.shape();
  expected_key[expected_key.size() - 2] = key.size(-2);
  FG_CHECK(key.shape() == expected_key, kOp,
           ": query and key must match in every dimension but the second to last, got query ",
           describe(query), ", key ", describe(key));
  const std::int64_t d = query.size(-1);
  FG_CHECK(d >= 1, kOp, ": the last dimension must not be empty, got query ", describe(query));
  if (!cuda::detail::has_flash_attention(d) || key.size(-2) != query.size(-2)) {
    return composed_attention(query, key, value, is_causal);
  }

  const Tensor q = as_heads(query), k = as_heads(key), v = as_heads(value);
  const Tensor out = empty(q.shape(), q.options());
  const Tensor logsumexp = empty({q.size(0), q.size(1), q.size(2)}, q.options());
  cuda::detail::flash_attention(out, logsumexp, q, k, v, is_causal,
                                cuda::detail::current_stream_of(out));
  const Tensor result = out.view(query.shape());
  // The backward kernel recomputes the attention weights tile by tile from q, k and logsumexp.
  if (needs_grad({query, key, value})) {
    record(result, kOp, {query, key, value},
           [q, k, v, out, logsumexp, is_causal, shape = query.shape(),
            need_q = query.requires_grad(), need_k = key.requires_grad(),
            need_v = value.requires_grad()](const Tensor& g) {
             // The kernel computes all three gradients in one pass.
             const Tensor grad_q = empty(q.shape(), q.options());
             const Tensor grad_k = empty(k.shape(), k.options());
             const Tensor grad_v = empty(v.shape(), v.options());
             cuda::detail::flash_attention_backward(grad_q, grad_k, grad_v, as_heads(g), q, k, v,
                                                    out, logsumexp, is_causal,
                                                    cuda::detail::current_stream_of(q));
             return Grads{need_q ? grad_q.view(shape) : Tensor(),
                          need_k ? grad_k.view(shape) : Tensor(),
                          need_v ? grad_v.view(shape) : Tensor()};
           });
  }
  return result;
}

Tensor embedding(const Tensor& weight, const Tensor& indices) {
  check_input("embedding", weight);
  check_input("embedding", indices);
  FG_CHECK(weight.device() == indices.device(),
           "embedding: weight and indices are on different devices, got ", describe(weight),
           " and ", describe(indices));
  FG_CHECK(weight.dim() == 2, "embedding: weight must be [num_embeddings, embedding_dim], got ",
           describe(weight));
  FG_CHECK(indices.dim() < kMaxDims, "embedding: indices may have at most ", kMaxDims - 1,
           " dimensions, got ", describe(indices));
  FG_CHECK(!indices.requires_grad(),
           "embedding: indices can't require grad (they aren't "
           "differentiable), got ",
           describe(indices));
  Shape shape = indices.shape();
  shape.push_back(weight.size(1));
  Tensor out = empty(shape, weight.options());
  cuda::detail::embedding(out, weight, indices, cuda::detail::current_stream_of(out));
  // Each output row is a copy of one weight row, so a weight row's gradient is the sum of the
  // gradients of the output rows that looked it up (a scatter-add).
  if (needs_grad({weight})) {
    record(out, "embedding", {weight},
           [indices = indices.detach(), rows = weight.size(0)](const Tensor& g) {
             const Tensor grad = g.contiguous();
             Tensor grad_weight = empty({rows, grad.size(grad.dim() - 1)}, grad.options());
             cuda::detail::embedding_backward(grad_weight, grad, indices,
                                              cuda::detail::current_stream_of(grad_weight));
             return Grads{grad_weight};
           });
  }
  return out;
}

Tensor im2col(const Tensor& x, std::int64_t kernel_size, std::int64_t stride,
              std::int64_t padding) {
  check_input("im2col", x);
  FG_CHECK(x.dim() == 4, "im2col: expected x [batch, channels, height, width], got ", describe(x));
  FG_CHECK(kernel_size >= 1, "im2col: kernel_size must be at least 1, got ", kernel_size);
  FG_CHECK(stride >= 1, "im2col: stride must be at least 1, got ", stride);
  FG_CHECK(padding >= 0, "im2col: padding must be non-negative, got ", padding);
  const std::int64_t padded_height = x.size(2) + 2 * padding;
  const std::int64_t padded_width = x.size(3) + 2 * padding;
  FG_CHECK(kernel_size <= padded_height && kernel_size <= padded_width, "im2col: kernel_size ",
           kernel_size, " is larger than the padded input ", padded_height, " x ", padded_width,
           " of ", describe(x), " with padding ", padding);
  const cuda::detail::Conv2dGeometry geometry{
      .batch = x.size(0),
      .channels = x.size(1),
      .height = x.size(2),
      .width = x.size(3),
      .kernel_size = kernel_size,
      .stride = stride,
      .padding = padding,
      .out_height = (padded_height - kernel_size) / stride + 1,
      .out_width = (padded_width - kernel_size) / stride + 1,
  };
  Tensor cols = empty({geometry.batch * geometry.out_height * geometry.out_width,
                       geometry.channels * kernel_size * kernel_size},
                      x.options());
  cuda::detail::im2col(cols, x, geometry, cuda::detail::current_stream_of(cols));
  // Every pixel is copied into several windows, so its gradient is the sum of the gradients of
  // its copies (col2im).
  if (needs_grad({x})) {
    record(cols, "im2col", {x}, [geometry](const Tensor& g) {
      const Tensor grad_cols = g.contiguous();
      Tensor grad_x = empty({geometry.batch, geometry.channels, geometry.height, geometry.width},
                            grad_cols.options());
      cuda::detail::col2im(grad_x, grad_cols, geometry, cuda::detail::current_stream_of(grad_x));
      return Grads{grad_x};
    });
  }
  return cols;
}

Tensor operator-(const Tensor& a) { return neg(a); }
Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }
Tensor operator+(const Tensor& a, float s) { return add(a, scalar_like("add", a, s)); }
Tensor operator-(const Tensor& a, float s) { return sub(a, scalar_like("sub", a, s)); }
Tensor operator*(const Tensor& a, float s) { return mul(a, scalar_like("mul", a, s)); }
Tensor operator/(const Tensor& a, float s) { return div(a, scalar_like("div", a, s)); }
Tensor operator+(float s, const Tensor& a) { return add(scalar_like("add", a, s), a); }
Tensor operator-(float s, const Tensor& a) { return sub(scalar_like("sub", a, s), a); }
Tensor operator*(float s, const Tensor& a) { return mul(scalar_like("mul", a, s), a); }
Tensor operator/(float s, const Tensor& a) { return div(scalar_like("div", a, s), a); }

}  // namespace flashgrad
