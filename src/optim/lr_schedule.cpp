#include "flashgrad/optim/lr_schedule.h"

#include <cmath>
#include <cstdint>
#include <numbers>

#include "flashgrad/core/error.h"

namespace flashgrad::optim {

WarmupCosine::WarmupCosine(WarmupCosineOptions options) : options_(options) {
  FG_CHECK(options.max_lr > 0.0f, "WarmupCosine: max_lr must be positive, got ", options.max_lr);
  FG_CHECK(options.min_lr > 0.0f && options.min_lr <= options.max_lr,
           "WarmupCosine: min_lr must be in (0, max_lr = ", options.max_lr, "], got ",
           options.min_lr);
  FG_CHECK(options.warmup_steps >= 0, "WarmupCosine: warmup_steps must be non-negative, got ",
           options.warmup_steps);
  FG_CHECK(options.decay_steps > options.warmup_steps, "WarmupCosine: decay_steps (",
           options.decay_steps, ") must be greater than warmup_steps (", options.warmup_steps, ")");
}

float WarmupCosine::lr(std::int64_t step) const {
  FG_CHECK(step >= 0, "WarmupCosine: step must be non-negative, got ", step);
  const double max_lr = options_.max_lr;
  const double min_lr = options_.min_lr;
  if (step < options_.warmup_steps) {
    return static_cast<float>(max_lr * static_cast<double>(step + 1) /
                              static_cast<double>(options_.warmup_steps + 1));
  }
  if (step > options_.decay_steps) return options_.min_lr;
  const double r = static_cast<double>(step - options_.warmup_steps) /
                   static_cast<double>(options_.decay_steps - options_.warmup_steps);
  return static_cast<float>(min_lr +
                            0.5 * (1.0 + std::cos(std::numbers::pi * r)) * (max_lr - min_lr));
}

}  // namespace flashgrad::optim
