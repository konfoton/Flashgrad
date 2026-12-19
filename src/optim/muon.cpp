#include "flashgrad/optim/muon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"

namespace flashgrad::optim {

namespace {

// Coefficients of the quintic Newton-Schulz map.
constexpr float kA = 3.4445f;
constexpr float kB = -4.7750f;
constexpr float kC = 2.0315f;

// Square root of a tensor with non-negative values, as exp(0.5 * log(x)) (no sqrt kernel).
Tensor sqrt_nonnegative(const Tensor& x) { return exp(log(x) * 0.5f); }

}  // namespace

Tensor newton_schulz(const Tensor& g, std::int64_t steps) {
  FG_CHECK(g.dim() == 2, "newton_schulz: expected a 2-D matrix, got ", describe(g));
  FG_CHECK(steps >= 1, "newton_schulz: steps must be at least 1, got ", steps);
  const bool tall = g.size(0) > g.size(1);
  Tensor x = tall ? g.t() : g;
  x = x / (sqrt_nonnegative(sum(x * x)) + 1e-7f);
  for (std::int64_t i = 0; i < steps; ++i) {
    const Tensor a = matmul(x, x.t());
    const Tensor b = kB * a + kC * matmul(a, a);
    x = kA * x + matmul(b, x);
  }
  return tall ? x.t() : x;
}

Muon::Muon(const std::vector<Tensor>& parameters, MuonOptions options)
    : Optimizer(parameters), options_(options), momentum_(parameters_.size()) {
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    FG_CHECK(parameters[i].dim() == 2, "Muon: parameter ", i, " ", describe(parameters[i]),
             " is not a 2-D matrix; optimize it with Adam");
  }
  FG_CHECK(options.lr > 0.0f, "Muon: lr must be positive, got ", options.lr);
  FG_CHECK(options.momentum >= 0.0f && options.momentum < 1.0f,
           "Muon: momentum must be in [0, 1), got ", options.momentum);
  FG_CHECK(options.ns_steps >= 1, "Muon: ns_steps must be at least 1, got ", options.ns_steps);
  FG_CHECK(options.weight_decay >= 0.0f, "Muon: weight_decay must be non-negative, got ",
           options.weight_decay);
}

void Muon::set_lr(float value) {
  FG_CHECK(value > 0.0f, "Muon: lr must be positive, got ", value);
  options_.lr = value;
}

void Muon::step() {
  const NoGradGuard no_grad;
  for (std::size_t i = 0; i < parameters_.size(); ++i) {
    const Tensor& parameter = parameters_[i];
    const Tensor grad = parameter.grad();
    if (!grad.defined()) continue;
    momentum_[i] = !momentum_[i].defined() ? grad : options_.momentum * momentum_[i] + grad;
    const Tensor update =
        options_.nesterov ? grad + options_.momentum * momentum_[i] : momentum_[i];
    const Tensor orthogonal = newton_schulz(update, options_.ns_steps);
    if (options_.weight_decay != 0.0f) parameter.mul_(1 - options_.lr * options_.weight_decay);
    parameter.sub_(options_.lr * 0.2f *
                   std::sqrt(static_cast<float>(std::max(orthogonal.size(0), orthogonal.size(1)))) *
                   orthogonal);
  }
}

}  // namespace flashgrad::optim
