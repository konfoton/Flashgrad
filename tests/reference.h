#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "flashgrad/core/random.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"

// Naive host references for the ops tests: plain loops over row-major std::vectors with
// double arithmetic. Test code only, never part of the library. The element type T is float
// for checking op results and double for the finite-difference gradient checks.
namespace ref {

using flashgrad::Shape;

inline std::int64_t count(const Shape& shape) {
  std::int64_t n = 1;
  for (const std::int64_t s : shape) n *= s;
  return n;
}

inline std::vector<std::int64_t> row_major_strides(const Shape& shape) {
  std::vector<std::int64_t> strides(shape.size(), 1);
  for (std::size_t d = shape.size(); d-- > 1;) strides[d - 1] = strides[d] * shape[d];
  return strides;
}

template <typename T, typename F>
std::vector<T> unary(const std::vector<T>& a, F f) {
  std::vector<T> out(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    out[i] = static_cast<T>(f(static_cast<double>(a[i])));
  }
  return out;
}

// `a` and `b` hold row-major values of shapes `as` and `bs`; the result has the broadcast
// shape `os`.
template <typename T, typename F>
std::vector<T> binary(const std::vector<T>& a, const Shape& as, const std::vector<T>& b,
                      const Shape& bs, const Shape& os, F f) {
  const auto a_strides = row_major_strides(as);
  const auto b_strides = row_major_strides(bs);
  const auto ndim = static_cast<std::int64_t>(os.size());
  const auto a_lead = ndim - static_cast<std::int64_t>(as.size());
  const auto b_lead = ndim - static_cast<std::int64_t>(bs.size());
  std::vector<T> out(static_cast<std::size_t>(count(os)));
  for (std::int64_t i = 0; i < count(os); ++i) {
    std::int64_t rest = i, ai = 0, bi = 0;
    for (std::int64_t d = ndim - 1; d >= 0; --d) {
      const std::int64_t pos = rest % os[d];
      rest /= os[d];
      if (d >= a_lead && as[d - a_lead] != 1) ai += pos * a_strides[d - a_lead];
      if (d >= b_lead && bs[d - b_lead] != 1) bi += pos * b_strides[d - b_lead];
    }
    out[i] = static_cast<T>(f(static_cast<double>(a[ai]), static_cast<double>(b[bi])));
  }
  return out;
}

// Reduces row-major `a` of `shape` along `dim`; the result is row-major with keepdim layout.
template <typename T, typename F>
std::vector<T> reduce(const std::vector<T>& a, const Shape& shape, std::int64_t dim, F f,
                      double init) {
  std::int64_t outer = 1, inner = 1;
  for (std::int64_t d = 0; d < dim; ++d) outer *= shape[d];
  for (std::int64_t d = dim + 1; d < static_cast<std::int64_t>(shape.size()); ++d) {
    inner *= shape[d];
  }
  const std::int64_t n = shape[dim];
  std::vector<T> out(static_cast<std::size_t>(outer * inner));
  for (std::int64_t o = 0; o < outer; ++o) {
    for (std::int64_t in = 0; in < inner; ++in) {
      double acc = init;
      for (std::int64_t k = 0; k < n; ++k) {
        acc = f(acc, static_cast<double>(a[(o * n + k) * inner + in]));
      }
      out[o * inner + in] = static_cast<T>(acc);
    }
  }
  return out;
}

inline double nan_max(double a, double b) { return (a > b || std::isnan(a)) ? a : b; }

// Row-major `a` [m, k] times row-major `b` [k, n].
template <typename T>
std::vector<T> matmul(const std::vector<T>& a, const std::vector<T>& b, std::int64_t m,
                      std::int64_t k, std::int64_t n) {
  std::vector<T> out(static_cast<std::size_t>(m * n));
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::int64_t p = 0; p < k; ++p) {
        acc += static_cast<double>(a[i * k + p]) * static_cast<double>(b[p * n + j]);
      }
      out[i * n + j] = static_cast<T>(acc);
    }
  }
  return out;
}

// Row-major batched `a` [batch, m, k] times `b` [batch, k, n], one matmul per matrix.
template <typename T>
std::vector<T> bmm(const std::vector<T>& a, const std::vector<T>& b, std::int64_t batch,
                   std::int64_t m, std::int64_t k, std::int64_t n) {
  std::vector<T> out;
  out.reserve(static_cast<std::size_t>(batch * m * n));
  for (std::int64_t i = 0; i < batch; ++i) {
    const std::vector<T> ai(a.begin() + i * m * k, a.begin() + (i + 1) * m * k);
    const std::vector<T> bi(b.begin() + i * k * n, b.begin() + (i + 1) * k * n);
    const std::vector<T> oi = matmul(ai, bi, m, k, n);
    out.insert(out.end(), oi.begin(), oi.end());
  }
  return out;
}

// RMSNorm of each row of row-major `x` [rows, d]: x / sqrt(mean(x^2) + eps) * weight, in
// double.
template <typename T>
std::vector<T> rms_norm(const std::vector<T>& x, const std::vector<T>& weight, std::int64_t d,
                        double eps) {
  std::vector<T> out(x.size());
  const std::int64_t rows = d == 0 ? 0 : static_cast<std::int64_t>(x.size()) / d;
  for (std::int64_t r = 0; r < rows; ++r) {
    double sum_sq = 0.0;
    for (std::int64_t i = 0; i < d; ++i) {
      sum_sq += static_cast<double>(x[r * d + i]) * static_cast<double>(x[r * d + i]);
    }
    const double scale = 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + eps);
    for (std::int64_t i = 0; i < d; ++i) {
      out[r * d + i] = static_cast<T>(static_cast<double>(x[r * d + i]) * scale *
                                      static_cast<double>(weight[i]));
    }
  }
  return out;
}

// Gradients of rms_norm for the output gradient `g` (row-major like x), in double:
// grad_x[i] = r * g[i] * w[i] - x[i] * r^3 * mean(g * w * x), grad_w = sum over rows of
// g * x * r, with r = 1 / sqrt(mean(x^2) + eps).
template <typename T>
std::pair<std::vector<T>, std::vector<T>> rms_norm_backward(const std::vector<T>& x,
                                                            const std::vector<T>& weight,
                                                            const std::vector<T>& g,
                                                            std::int64_t d, double eps) {
  std::vector<T> grad_x(x.size());
  std::vector<double> grad_w(static_cast<std::size_t>(d), 0.0);
  const std::int64_t rows = d == 0 ? 0 : static_cast<std::int64_t>(x.size()) / d;
  for (std::int64_t r = 0; r < rows; ++r) {
    double sum_sq = 0.0, sum_gwx = 0.0;
    for (std::int64_t i = 0; i < d; ++i) {
      const double xi = x[r * d + i], gi = g[r * d + i], wi = weight[i];
      sum_sq += xi * xi;
      sum_gwx += gi * wi * xi;
    }
    const double rs = 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + eps);
    const double coef = rs * rs * rs * sum_gwx / static_cast<double>(d);
    for (std::int64_t i = 0; i < d; ++i) {
      const double xi = x[r * d + i], gi = g[r * d + i], wi = weight[i];
      grad_x[r * d + i] = static_cast<T>(rs * gi * wi - coef * xi);
      grad_w[i] += gi * xi * rs;
    }
  }
  return {grad_x, std::vector<T>(grad_w.begin(), grad_w.end())};
}

// Sizes of a scaled dot-product attention: `matrices` independent q [l, d], k and v [s, d].
struct AttentionSize {
  std::int64_t matrices, l, s, d;
  bool causal = false;  // query i sees only the keys j <= i
};

// The attention weights softmax(q @ k^T / sqrt(d)) [matrices, l, s] of row-major q and k, in
// double; 0 for masked keys.
template <typename T>
std::vector<double> attention_weights(const std::vector<T>& q, const std::vector<T>& k,
                                      const AttentionSize& n) {
  std::vector<double> p(static_cast<std::size_t>(n.matrices * n.l * n.s), 0.0);
  for (std::int64_t m = 0; m < n.matrices; ++m) {
    for (std::int64_t i = 0; i < n.l; ++i) {
      double* const row = p.data() + (m * n.l + i) * n.s;
      const std::int64_t visible = n.causal && i + 1 < n.s ? i + 1 : n.s;
      double max = -std::numeric_limits<double>::infinity();
      for (std::int64_t j = 0; j < visible; ++j) {
        for (std::int64_t c = 0; c < n.d; ++c) {
          row[j] += static_cast<double>(q[(m * n.l + i) * n.d + c]) *
                    static_cast<double>(k[(m * n.s + j) * n.d + c]);
        }
        row[j] /= std::sqrt(static_cast<double>(n.d));
        max = nan_max(max, row[j]);
      }
      double sum = 0.0;
      for (std::int64_t j = 0; j < visible; ++j) sum += row[j] = std::exp(row[j] - max);
      for (std::int64_t j = 0; j < visible; ++j) row[j] /= sum;
    }
  }
  return p;
}

// attention_weights(q, k) @ v, row-major [matrices, l, d].
template <typename T>
std::vector<T> attention(const std::vector<T>& q, const std::vector<T>& k,
                         const std::vector<T>& v, const AttentionSize& n) {
  const std::vector<double> p = attention_weights(q, k, n);
  const std::vector<double> out =
      bmm(p, std::vector<double>(v.begin(), v.end()), n.matrices, n.l, n.s, n.d);
  return std::vector<T>(out.begin(), out.end());
}

struct AttentionGrads {
  std::vector<float> q, k, v;
};

// Gradients of attention for the output gradient `g`, in double, one score at a time:
// dS_ij = P_ij * (g_i . v_j - g_i . out_i) / sqrt(d).
inline AttentionGrads attention_backward(const std::vector<float>& q, const std::vector<float>& k,
                                         const std::vector<float>& v, const std::vector<float>& g,
                                         const AttentionSize& n) {
  const std::vector<double> p = attention_weights(q, k, n);
  const std::vector<double> out =
      bmm(p, std::vector<double>(v.begin(), v.end()), n.matrices, n.l, n.s, n.d);
  std::vector<double> gq(q.size(), 0.0), gk(k.size(), 0.0), gv(v.size(), 0.0);
  for (std::int64_t m = 0; m < n.matrices; ++m) {
    for (std::int64_t i = 0; i < n.l; ++i) {
      const std::int64_t qi = (m * n.l + i) * n.d;
      for (std::int64_t j = 0; j < n.s; ++j) {
        const std::int64_t kj = (m * n.s + j) * n.d;
        const double p_ij = p[(m * n.l + i) * n.s + j];
        double ds = 0.0;
        for (std::int64_t c = 0; c < n.d; ++c) {
          ds += static_cast<double>(g[qi + c]) * (static_cast<double>(v[kj + c]) - out[qi + c]);
        }
        ds *= p_ij / std::sqrt(static_cast<double>(n.d));
        for (std::int64_t c = 0; c < n.d; ++c) {
          gq[qi + c] += ds * static_cast<double>(k[kj + c]);
          gk[kj + c] += ds * static_cast<double>(q[qi + c]);
          gv[kj + c] += p_ij * static_cast<double>(g[qi + c]);
        }
      }
    }
  }
  return {std::vector<float>(gq.begin(), gq.end()), std::vector<float>(gk.begin(), gk.end()),
          std::vector<float>(gv.begin(), gv.end())};
}

// log_softmax of row-major `a` of `shape` along `dim`, in double.
template <typename T>
std::vector<T> log_softmax(const std::vector<T>& a, const Shape& shape, std::int64_t dim) {
  std::int64_t outer = 1, inner = 1;
  for (std::int64_t d = 0; d < dim; ++d) outer *= shape[d];
  for (std::int64_t d = dim + 1; d < static_cast<std::int64_t>(shape.size()); ++d) {
    inner *= shape[d];
  }
  const std::int64_t n = shape[dim];
  std::vector<T> out(a.size());
  for (std::int64_t o = 0; o < outer; ++o) {
    for (std::int64_t in = 0; in < inner; ++in) {
      const auto at = [&](std::int64_t k) { return (o * n + k) * inner + in; };
      double max = -std::numeric_limits<double>::infinity();
      for (std::int64_t k = 0; k < n; ++k) max = nan_max(max, static_cast<double>(a[at(k)]));
      double sum = 0.0;
      for (std::int64_t k = 0; k < n; ++k) sum += std::exp(static_cast<double>(a[at(k)]) - max);
      for (std::int64_t k = 0; k < n; ++k) {
        out[at(k)] = static_cast<T>(static_cast<double>(a[at(k)]) - max - std::log(sum));
      }
    }
  }
  return out;
}

// Layer norm of each length-`d` row of the row-major `x`:
//   (x - mean) / sqrt(var + eps) * weight + bias   (biased variance, two passes, in double)
// An empty `weight` or `bias` stands for ones or zeros.
template <typename T>
std::vector<T> layer_norm(const std::vector<T>& x, std::int64_t d, const std::vector<T>& weight,
                          const std::vector<T>& bias, double eps) {
  std::vector<T> out(x.size());
  if (d == 0) return out;
  const std::int64_t rows = static_cast<std::int64_t>(x.size()) / d;
  for (std::int64_t r = 0; r < rows; ++r) {
    const auto at = [&](std::int64_t i) { return static_cast<std::size_t>(r * d + i); };
    double mean = 0.0;
    for (std::int64_t i = 0; i < d; ++i) mean += static_cast<double>(x[at(i)]);
    mean /= static_cast<double>(d);
    double var = 0.0;
    for (std::int64_t i = 0; i < d; ++i) {
      const double c = static_cast<double>(x[at(i)]) - mean;
      var += c * c;
    }
    var /= static_cast<double>(d);
    const double rstd = 1.0 / std::sqrt(var + eps);
    for (std::int64_t i = 0; i < d; ++i) {
      double v = (static_cast<double>(x[at(i)]) - mean) * rstd;
      if (!weight.empty()) v *= static_cast<double>(weight[static_cast<std::size_t>(i)]);
      if (!bias.empty()) v += static_cast<double>(bias[static_cast<std::size_t>(i)]);
      out[at(i)] = static_cast<T>(v);
    }
  }
  return out;
}

// Embedding lookup: row-major `weight` [rows, dim] gathered by `indices` (row numbers as
// floats, row-major); the result is row-major [indices.size(), dim]. An index that isn't an
// integer in [0, rows) gives a row of NaN.
template <typename T>
std::vector<T> embedding(const std::vector<T>& weight, std::int64_t rows, std::int64_t dim,
                         const std::vector<float>& indices) {
  std::vector<T> out(indices.size() * static_cast<std::size_t>(dim));
  for (std::size_t n = 0; n < indices.size(); ++n) {
    const double v = indices[n];
    const bool valid = v >= 0.0 && v < static_cast<double>(rows) && v == std::floor(v);
    for (std::int64_t c = 0; c < dim; ++c) {
      out[n * dim + c] = valid ? weight[static_cast<std::int64_t>(v) * dim + c]
                               : std::numeric_limits<T>::quiet_NaN();
    }
  }
  return out;
}

// im2col (see flashgrad::im2col) of row-major x with shape [b, c, h, w]; the result is
// row-major [b * oh * ow, c * k * k].
template <typename T>
std::vector<T> im2col(const std::vector<T>& x, const Shape& shape, std::int64_t k,
                      std::int64_t stride, std::int64_t padding) {
  const std::int64_t b = shape[0], c = shape[1], h = shape[2], w = shape[3];
  const std::int64_t oh = (h + 2 * padding - k) / stride + 1;
  const std::int64_t ow = (w + 2 * padding - k) / stride + 1;
  std::vector<T> out(static_cast<std::size_t>(b * oh * ow * c * k * k));
  std::size_t at = 0;
  for (std::int64_t n = 0; n < b; ++n) {
    for (std::int64_t i = 0; i < oh; ++i) {
      for (std::int64_t j = 0; j < ow; ++j) {
        for (std::int64_t ch = 0; ch < c; ++ch) {
          for (std::int64_t ki = 0; ki < k; ++ki) {
            for (std::int64_t kj = 0; kj < k; ++kj) {
              const std::int64_t y = i * stride - padding + ki;
              const std::int64_t x_pos = j * stride - padding + kj;
              const bool inside = y >= 0 && y < h && x_pos >= 0 && x_pos < w;
              out[at++] = inside ? x[((n * c + ch) * h + y) * w + x_pos] : T(0);
            }
          }
        }
      }
    }
  }
  return out;
}

// conv2d (see flashgrad::nn::functional::conv2d) of row-major x [b, c, h, w] with row-major
// weight [o, c, k, k] and bias [o] (empty for none); the result is row-major [b, o, oh, ow].
template <typename T>
std::vector<T> conv2d(const std::vector<T>& x, const Shape& x_shape, const std::vector<T>& weight,
                      const Shape& weight_shape, const std::vector<T>& bias, std::int64_t stride,
                      std::int64_t padding) {
  const std::int64_t b = x_shape[0], c = x_shape[1], h = x_shape[2], w = x_shape[3];
  const std::int64_t o = weight_shape[0], k = weight_shape[2];
  const std::int64_t oh = (h + 2 * padding - k) / stride + 1;
  const std::int64_t ow = (w + 2 * padding - k) / stride + 1;
  std::vector<T> out(static_cast<std::size_t>(b * o * oh * ow));
  std::size_t at = 0;
  for (std::int64_t n = 0; n < b; ++n) {
    for (std::int64_t oc = 0; oc < o; ++oc) {
      for (std::int64_t i = 0; i < oh; ++i) {
        for (std::int64_t j = 0; j < ow; ++j) {
          double acc = bias.empty() ? 0.0 : static_cast<double>(bias[oc]);
          for (std::int64_t ch = 0; ch < c; ++ch) {
            for (std::int64_t ki = 0; ki < k; ++ki) {
              for (std::int64_t kj = 0; kj < k; ++kj) {
                const std::int64_t y = i * stride - padding + ki;
                const std::int64_t x_pos = j * stride - padding + kj;
                if (y < 0 || y >= h || x_pos < 0 || x_pos >= w) continue;
                acc += static_cast<double>(weight[((oc * c + ch) * k + ki) * k + kj]) *
                       static_cast<double>(x[((n * c + ch) * h + y) * w + x_pos]);
              }
            }
          }
          out[at++] = static_cast<T>(acc);
        }
      }
    }
  }
  return out;
}

// Sets the elements of a view (shape, strides, offset) of the storage `values` to `value`.
inline void fill_view(std::vector<float>& values, const Shape& shape,
                      const std::vector<std::int64_t>& strides, std::int64_t offset, float value) {
  const std::vector<std::int64_t> index_strides = row_major_strides(shape);
  for (std::int64_t i = 0; i < count(shape); ++i) {
    std::int64_t at = offset;
    for (std::size_t d = 0; d < shape.size(); ++d) {
      at += i / index_strides[d] % shape[d] * strides[d];
    }
    values[static_cast<std::size_t>(at)] = value;
  }
}

// The elements of a view (shape, strides, offset) of the row-major `values`, in row-major
// order of the view.
template <typename T>
std::vector<T> gather(const std::vector<T>& values, const Shape& shape,
                      const std::vector<std::int64_t>& strides, std::int64_t offset = 0) {
  const std::vector<std::int64_t> index_strides = row_major_strides(shape);
  std::vector<T> out(static_cast<std::size_t>(count(shape)));
  for (std::int64_t i = 0; i < count(shape); ++i) {
    std::int64_t at = offset;
    for (std::size_t d = 0; d < shape.size(); ++d) {
      at += i / index_strides[d] % shape[d] * strides[d];
    }
    out[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(at)];
  }
  return out;
}

// ---- Helpers --------------------------------------------------------------------------

// A random CUDA tensor; each standard normal value is passed through `transform` first.
template <typename T>
flashgrad::Tensor random_cuda(const Shape& shape, std::uint64_t seed, T transform) {
  flashgrad::Generator gen(seed);
  std::vector<float> values = flashgrad::randn(shape, {}, &gen).to_vector();
  for (float& v : values) v = transform(v);
  return flashgrad::tensor(values, shape).cuda();
}

inline flashgrad::Tensor random_cuda(const Shape& shape, std::uint64_t seed) {
  return random_cuda(shape, seed, [](float v) { return v; });
}

// Elementwise |actual - expected| <= atol + rtol * |expected|; NaN matches only NaN.
// rtol = atol = 0 asks for an exact match.
inline ::testing::AssertionResult close(const std::vector<float>& actual,
                                        const std::vector<float>& expected, double rtol = 0.0,
                                        double atol = 0.0) {
  if (actual.size() != expected.size()) {
    return ::testing::AssertionFailure()
           << "size " << actual.size() << " != expected size " << expected.size();
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double x = actual[i], y = expected[i];
    const bool ok = std::isnan(y) ? std::isnan(x)
                                  : (x == y || std::abs(x - y) <= atol + rtol * std::abs(y));
    if (!ok) {
      return ::testing::AssertionFailure()
             << "element " << i << ": got " << x << ", expected " << y << " (rtol=" << rtol
             << ", atol=" << atol << ")";
    }
  }
  return ::testing::AssertionSuccess();
}

}  // namespace ref
