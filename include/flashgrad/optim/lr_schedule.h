#pragma once

#include <cstdint>

namespace flashgrad::optim {

struct WarmupCosineOptions {
  float max_lr = 1e-3f;           // peak, reached at the end of the warmup; > 0
  float min_lr = 1e-4f;           // floor after the decay; in (0, max_lr]
  std::int64_t warmup_steps = 0;  // >= 0
  std::int64_t decay_steps = 1;   // step at which the decay ends; > warmup_steps
};

// Learning rate with a linear warmup followed by a cosine decay, as used to train GPT-2 and in
// nanoGPT. For step = 0, 1, 2, ...:
//
//   step < warmup_steps:     max_lr * (step + 1) / (warmup_steps + 1)
//   step <= decay_steps:     min_lr + 0.5 * (1 + cos(pi * r)) * (max_lr - min_lr),
//                            r = (step - warmup_steps) / (decay_steps - warmup_steps)
//   step > decay_steps:      min_lr
//
// The schedule only computes the value; set it on the optimizers before each step:
//
//   const optim::WarmupCosine schedule({.max_lr = 1e-3f, .min_lr = 1e-4f,
//                                       .warmup_steps = 100, .decay_steps = 5000});
//   for (std::int64_t step = 0; step < 5000; ++step) {
//     ... loss.backward();
//     optimizer.set_lr(schedule.lr(step));
//     optimizer.step();
//   }
class WarmupCosine {
 public:
  explicit WarmupCosine(WarmupCosineOptions options);

  // The learning rate for `step` (>= 0).
  float lr(std::int64_t step) const;

  const WarmupCosineOptions& options() const { return options_; }

 private:
  WarmupCosineOptions options_;
};

}  // namespace flashgrad::optim
