#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/nn/sequential.h"
#include "flashgrad/optim/adam.h"
#include "flashgrad/optim/muon.h"
#include "reference.h"

// optim::newton_schulz and optim::Muon, against host references in double.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
namespace optim = flashgrad::optim;
using fg::Tensor;
using Matrix = std::vector<double>;  // row-major

Matrix transpose(const Matrix& a, std::int64_t rows, std::int64_t cols) {
  Matrix out(a.size());
  for (std::int64_t i = 0; i < rows; ++i) {
    for (std::int64_t j = 0; j < cols; ++j) out[j * rows + i] = a[i * cols + j];
  }
  return out;
}

// newton_schulz in double: the same iteration, the same transpose of tall matrices.
Matrix newton_schulz_ref(Matrix g, std::int64_t rows, std::int64_t cols, std::int64_t steps) {
  const bool tall = rows > cols;
  if (tall) {
    g = transpose(g, rows, cols);
    std::swap(rows, cols);
  }
  double norm = 0.0;
  for (double v : g) norm += v * v;
  norm = std::sqrt(norm) + 1e-7;
  for (double& v : g) v /= norm;
  for (std::int64_t s = 0; s < steps; ++s) {
    const Matrix a = ref::matmul(g, transpose(g, rows, cols), rows, cols, rows);
    const Matrix aa = ref::matmul(a, a, rows, rows, rows);
    Matrix b(a.size());
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = -4.7750 * a[i] + 2.0315 * aa[i];
    const Matrix bg = ref::matmul(b, g, rows, rows, cols);
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = 3.4445 * g[i] + bg[i];
  }
  return tall ? transpose(g, rows, cols) : g;
}

std::vector<float> to_float(const Matrix& a) { return std::vector<float>(a.begin(), a.end()); }
Matrix to_double(const std::vector<float>& a) { return Matrix(a.begin(), a.end()); }

// The largest eigenvalue of the symmetric positive semi-definite n x n matrix s, by power
// iteration.
double largest_eigenvalue(const Matrix& s, std::int64_t n) {
  Matrix v(static_cast<std::size_t>(n), 1.0);
  double lambda = 0.0;
  for (int it = 0; it < 500; ++it) {
    const Matrix w = ref::matmul(s, v, n, n, 1);
    double norm = 0.0;
    for (double x : w) norm += x * x;
    norm = std::sqrt(norm);
    if (norm == 0.0) return 0.0;
    lambda = norm;
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = w[i] / norm;
  }
  return lambda;
}

// The parameter values after each step of Muon, starting from p [rows, cols].
std::vector<Matrix> muon_ref(Matrix p, std::int64_t rows, std::int64_t cols,
                             const std::vector<Matrix>& grads, const optim::MuonOptions& o) {
  Matrix m(p.size(), 0.0);
  const double mu = o.momentum;
  const double scale =
      static_cast<double>(o.lr) * 0.2 * std::sqrt(static_cast<double>(std::max(rows, cols)));
  std::vector<Matrix> history;
  for (const Matrix& g : grads) {
    Matrix u(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) {
      m[i] = mu * m[i] + g[i];
      u[i] = o.nesterov ? g[i] + mu * m[i] : m[i];
    }
    const Matrix orth = newton_schulz_ref(u, rows, cols, o.ns_steps);
    for (std::size_t i = 0; i < p.size(); ++i) {
      p[i] *= 1.0 - static_cast<double>(o.lr) * o.weight_decay;
      p[i] -= scale * orth[i];
    }
    history.push_back(p);
  }
  return history;
}

// Runs Muon on a [3, 5] matrix with fixed random gradients and compares every step with
// muon_ref.
void check_against_reference(const optim::MuonOptions& options) {
  constexpr std::int64_t kRows = 3, kCols = 5;
  const Tensor p = ref::random_cuda({kRows, kCols}, 1).requires_grad_();
  const Matrix start = to_double(p.to_vector());
  std::vector<Matrix> grads;
  for (std::uint64_t seed = 10; seed < 14; ++seed) {
    grads.push_back(to_double(ref::random_cuda({kRows, kCols}, seed).to_vector()));
  }
  const auto expected = muon_ref(start, kRows, kCols, grads, options);
  optim::Muon muon({p}, options);
  for (std::size_t t = 0; t < grads.size(); ++t) {
    p.set_grad(fg::tensor(to_float(grads[t]), {kRows, kCols}, fg::Device::cuda()));
    muon.step();
    EXPECT_TRUE(ref::close(p.to_vector(), to_float(expected[t]), 1e-4, 1e-5)) << "step " << t + 1;
  }
}

// ---- newton_schulz ---------------------------------------------------------------------

TEST(NewtonSchulz, RejectsNonMatricesAndZeroSteps) {
  EXPECT_THROW(optim::newton_schulz(fg::ones({3})), fg::Error);
  EXPECT_THROW(optim::newton_schulz(fg::ones({2, 2, 2})), fg::Error);
  EXPECT_THROW(optim::newton_schulz(fg::ones({2, 2}), 0), fg::Error);
}

TEST(NewtonSchulz, MatchesReference) {
  SKIP_IF_NO_CUDA();
  const std::vector<fg::Shape> shapes = {{4, 4}, {3, 7}, {7, 3}, {1, 5}};
  std::uint64_t seed = 20;
  for (const fg::Shape& shape : shapes) {
    const Tensor g = ref::random_cuda(shape, seed++);
    const Tensor o = optim::newton_schulz(g);
    ASSERT_EQ(o.shape(), shape);
    const Matrix expected = newton_schulz_ref(to_double(g.to_vector()), shape[0], shape[1], 5);
    EXPECT_TRUE(ref::close(o.to_vector(), to_float(expected), 1e-3, 1e-4))
        << "shape [" << shape[0] << ", " << shape[1] << "]";
  }
}

TEST(NewtonSchulz, DiagonalMatrixBecomesAboutTheIdentity) {
  SKIP_IF_NO_CUDA();
  // diag(3, 1) = U S V^T with U = V = I, so the result should be about I.
  const Tensor o = optim::newton_schulz(fg::tensor({3.0f, 0.0f, 0.0f, 1.0f}, {2, 2},
                                                   fg::Device::cuda()));
  const std::vector<float> values = o.to_vector();
  EXPECT_GT(values[0], 0.6f);
  EXPECT_LT(values[0], 1.3f);
  EXPECT_GT(values[3], 0.6f);
  EXPECT_LT(values[3], 1.3f);
  EXPECT_NEAR(values[1], 0.0f, 1e-6f);
  EXPECT_NEAR(values[2], 0.0f, 1e-6f);
}

TEST(NewtonSchulz, SingularValuesEndUpNearOne) {
  SKIP_IF_NO_CUDA();
  // The singular values of a random 16 x 32 matrix spread over about [1.7, 9.6]; afterwards
  // they should all be roughly 1. The eigenvalues of O O^T are their squares.
  constexpr std::int64_t kRows = 16, kCols = 32;
  const Tensor o = optim::newton_schulz(ref::random_cuda({kRows, kCols}, 3));
  const Matrix values = to_double(o.to_vector());
  const Matrix gram = ref::matmul(values, transpose(values, kRows, kCols), kRows, kCols, kRows);
  const double largest = largest_eigenvalue(gram, kRows);
  // The smallest eigenvalue of gram is 2 - (the largest of 2 I - gram), valid while gram < 2 I.
  Matrix shifted(gram.size());
  for (std::int64_t i = 0; i < kRows; ++i) {
    for (std::int64_t j = 0; j < kRows; ++j) {
      shifted[i * kRows + j] = (i == j ? 2.0 : 0.0) - gram[i * kRows + j];
    }
  }
  const double smallest = 2.0 - largest_eigenvalue(shifted, kRows);
  EXPECT_LT(std::sqrt(largest), 1.4);
  EXPECT_GT(std::sqrt(smallest), 0.5);
}

// ---- Muon --------------------------------------------------------------------------------

TEST(Muon, RejectsInvalidOptions) {
  const std::vector<Tensor> params = {fg::ones({2, 3}).requires_grad_()};
  EXPECT_NO_THROW(optim::Muon(params, {}));
  EXPECT_THROW(optim::Muon(params, {.lr = 0.0f}), fg::Error);
  EXPECT_THROW(optim::Muon(params, {.momentum = 1.0f}), fg::Error);
  EXPECT_THROW(optim::Muon(params, {.momentum = -0.1f}), fg::Error);
  EXPECT_THROW(optim::Muon(params, {.ns_steps = 0}), fg::Error);
  EXPECT_THROW(optim::Muon(params, {.weight_decay = -0.1f}), fg::Error);
}

TEST(Muon, SetLrChangesTheLearningRate) {
  optim::Muon muon({fg::ones({2, 3}).requires_grad_()}, {.lr = 0.02f});
  EXPECT_EQ(muon.lr(), 0.02f);
  muon.set_lr(0.01f);
  EXPECT_EQ(muon.lr(), 0.01f);
  EXPECT_THROW(muon.set_lr(-0.01f), fg::Error);
  EXPECT_EQ(muon.lr(), 0.01f);
}

TEST(Muon, RejectsParametersThatAreNotMatrices) {
  const Tensor matrix = fg::ones({2, 3}).requires_grad_();
  const Tensor bias = fg::ones({3}).requires_grad_();
  EXPECT_THROW(optim::Muon({matrix, bias}, {}), fg::Error);
  EXPECT_THROW(optim::Muon({fg::ones({1, 2, 3}).requires_grad_()}, {}), fg::Error);
}

TEST(Muon, MatchesReference) {
  SKIP_IF_NO_CUDA();
  check_against_reference({.lr = 0.02f});
}

TEST(Muon, WithoutNesterovMatchesReference) {
  SKIP_IF_NO_CUDA();
  check_against_reference({.lr = 0.02f, .nesterov = false});
}

TEST(Muon, WeightDecayMatchesReference) {
  SKIP_IF_NO_CUDA();
  check_against_reference({.lr = 0.02f, .momentum = 0.9f, .weight_decay = 0.1f});
}

TEST(Muon, SkipsParametersWithoutAGradientAndKeepsGradients) {
  SKIP_IF_NO_CUDA();
  const Tensor with = ref::random_cuda({2, 3}, 4).requires_grad_();
  const Tensor grad = ref::random_cuda({2, 3}, 5);
  with.set_grad(grad);
  const std::vector<float> start = with.to_vector();
  const Tensor without = ref::random_cuda({3, 2}, 6).requires_grad_();
  const std::vector<float> without_start = without.to_vector();
  optim::Muon muon({with, without}, {.lr = 0.1f});
  muon.step();
  EXPECT_NE(with.to_vector(), start);
  EXPECT_EQ(without.to_vector(), without_start);
  EXPECT_EQ(with.grad().to_vector(), grad.to_vector());
  EXPECT_TRUE(with.is_leaf());
}

// Fraction of rows whose largest logit is at the label's position.
float accuracy(const Tensor& logits, const Tensor& label) {
  const std::int64_t n = logits.size(0), classes = logits.size(1);
  const Tensor one_hot =
      fg::eq(label.view({n, 1}), fg::arange(static_cast<double>(classes), logits.options()));
  const Tensor is_max = fg::eq(logits, fg::max(logits, 1, /*keepdim=*/true));
  return fg::sum(is_max * one_hot).item() / static_cast<float>(n);
}

TEST(Muon, WithAdamForBiasesTrainsAnMLP) {
  SKIP_IF_NO_CUDA();
  // Label = sign of x0 * x1, which a linear model can't separate. Muon updates the weight
  // matrices, Adam the biases.
  const fg::Device gpu = fg::Device::cuda();
  fg::manual_seed(7);
  const Tensor x = fg::randn({256, 2}, {.device = gpu});
  const Tensor label = fg::lt(fg::zeros({}, {.device = gpu}), x.select(1, 0) * x.select(1, 1));
  nn::MLP model({2, 64, 64, 2}, {.device = gpu});

  std::vector<Tensor> matrices, others;
  for (const Tensor& p : model.parameters()) (p.dim() == 2 ? matrices : others).push_back(p);
  ASSERT_EQ(matrices.size(), 3u);
  ASSERT_EQ(others.size(), 3u);
  optim::Muon muon(matrices, {.lr = 0.02f});
  optim::Adam adam(others, {.lr = 0.01f, .decoupled_weight_decay = true});

  float acc = 0.0f;
  for (int step = 1; step <= 600; ++step) {
    const Tensor logits = model(x);
    const Tensor loss = nn::cross_entropy(logits, label);
    muon.zero_grad();
    adam.zero_grad();
    loss.backward();
    muon.step();
    adam.step();
    if (step % 50 == 0) {
      acc = accuracy(logits.detach(), label);
      if (acc > 0.95f) break;
    }
  }
  EXPECT_GT(acc, 0.9f);
}

}  // namespace
