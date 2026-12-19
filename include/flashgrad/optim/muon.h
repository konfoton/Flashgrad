#pragma once

#include <cstdint>
#include <vector>

#include "flashgrad/core/tensor.h"
#include "flashgrad/optim/optimizer.h"

namespace flashgrad::optim {

struct MuonOptions {
  float lr = 1e-3f;            // > 0; AdamW-like values work (see the scaling below)
  float momentum = 0.95f;      // in [0, 1)
  bool nesterov = true;
  std::int64_t ns_steps = 5;   // Newton-Schulz iterations, >= 1
  float weight_decay = 0.0f;   // decoupled, as in AdamW; >= 0
};

// Approximately orthogonalizes the 2-D matrix g: for g = U S V^T it returns about U V^T, i.e.
// g with every singular value replaced by roughly 1 (they land around 0.7 - 1.2, which is
// enough in practice). Starting from X = g / (||g||_F + 1e-7), it applies `steps` times the
// quintic Newton-Schulz map
//
//   A = X X^T,   X = a X + (b A + c A A) X,   (a, b, c) = (3.4445, -4.7750, 2.0315)
//
// using only matmuls, so it runs on the GPU. A tall matrix (rows > cols) is transposed first
// and back at the end, so that A is the smaller of the two Gram matrices.
Tensor newton_schulz(const Tensor& g, std::int64_t steps = 5);

// Muon (Keller Jordan, 2024): momentum SGD whose update matrix is orthogonalized, so every
// direction of a weight matrix gets a step of the same size. For W [rows, cols] with gradient G:
//
//   M = momentum * M + G                       (M starts at zero)
//   U = G + momentum * M     with nesterov,    U = M without
//   O = newton_schulz(U, ns_steps)
//   W = W * (1 - lr * weight_decay)
//   W = W - lr * 0.2 * sqrt(max(rows, cols)) * O
//
// The factor 0.2 * sqrt(max(rows, cols)) (Moonshot AI's Moonlight) makes the RMS of an update
// about that of an AdamW update, so learning rates and weight decay carry over from AdamW.
//
// Muon is only for 2-D weight matrices: every parameter must be 2-D. Optimize the others
// (biases; in large models also embeddings and the output layer) with AdamW:
//
//   std::vector<Tensor> matrices, others;
//   for (const Tensor& p : model.parameters()) (p.dim() == 2 ? matrices : others).push_back(p);
//   optim::Muon muon(matrices, {.lr = 0.02f});
//   optim::Adam adam(others, {.lr = 0.01f, .decoupled_weight_decay = true});
//   ... loss.backward(); muon.step(); adam.step();
class Muon : public Optimizer {
 public:
  Muon(const std::vector<Tensor>& parameters, MuonOptions options);

  void step() override;
  float lr() const override { return options_.lr; }
  void set_lr(float value) override;

  const MuonOptions& options() const { return options_; }

 private:
  MuonOptions options_;
  std::vector<Tensor> momentum_;  // one per parameter; undefined until its first step
};

}  // namespace flashgrad::optim
