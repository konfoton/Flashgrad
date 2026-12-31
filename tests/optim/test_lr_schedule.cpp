#include "flashgrad/optim/lr_schedule.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <numbers>

#include "flashgrad/core/error.h"

// optim::WarmupCosine, against the formula evaluated in double. Host only.
namespace {

namespace fg = flashgrad;
namespace optim = flashgrad::optim;

// nanoGPT's get_lr, in double.
double reference_lr(std::int64_t step, double max_lr, double min_lr, std::int64_t warmup,
                    std::int64_t decay) {
  if (step < warmup)
    return max_lr * static_cast<double>(step + 1) / static_cast<double>(warmup + 1);
  if (step > decay) return min_lr;
  const double r = static_cast<double>(step - warmup) / static_cast<double>(decay - warmup);
  return min_lr + 0.5 * (1.0 + std::cos(std::numbers::pi * r)) * (max_lr - min_lr);
}

TEST(WarmupCosine, RejectsInvalidOptions) {
  EXPECT_NO_THROW(optim::WarmupCosine({}));
  EXPECT_THROW(optim::WarmupCosine({.max_lr = 0.0f}), fg::Error);
  EXPECT_THROW(optim::WarmupCosine({.max_lr = 1e-3f, .min_lr = 0.0f}), fg::Error);
  EXPECT_THROW(optim::WarmupCosine({.max_lr = 1e-3f, .min_lr = 2e-3f}), fg::Error);
  EXPECT_THROW(optim::WarmupCosine({.warmup_steps = -1}), fg::Error);
  EXPECT_THROW(optim::WarmupCosine({.warmup_steps = 10, .decay_steps = 10}), fg::Error);
  EXPECT_THROW(optim::WarmupCosine({}).lr(-1), fg::Error);
}

TEST(WarmupCosine, MatchesTheFormula) {
  const optim::WarmupCosine schedule(
      {.max_lr = 1e-3f, .min_lr = 1e-4f, .warmup_steps = 100, .decay_steps = 5000});
  for (std::int64_t step = 0; step <= 5200; step += 7) {
    const double expected = reference_lr(step, 1e-3f, 1e-4f, 100, 5000);
    EXPECT_NEAR(schedule.lr(step), expected, 1e-6 * expected) << "step " << step;
  }
}

TEST(WarmupCosine, Landmarks) {
  const optim::WarmupCosine schedule(
      {.max_lr = 1.0f, .min_lr = 0.1f, .warmup_steps = 9, .decay_steps = 109});
  EXPECT_FLOAT_EQ(schedule.lr(0), 0.1f);    // 1 * 1 / 10
  EXPECT_FLOAT_EQ(schedule.lr(8), 0.9f);    // last warmup step
  EXPECT_FLOAT_EQ(schedule.lr(9), 1.0f);    // peak: r = 0
  EXPECT_FLOAT_EQ(schedule.lr(59), 0.55f);  // halfway through the decay: (max + min) / 2
  EXPECT_FLOAT_EQ(schedule.lr(109), 0.1f);  // r = 1
  EXPECT_FLOAT_EQ(schedule.lr(110), 0.1f);
  EXPECT_FLOAT_EQ(schedule.lr(1000000), 0.1f);
}

TEST(WarmupCosine, WithoutWarmupStartsAtThePeak) {
  const optim::WarmupCosine schedule({.max_lr = 0.5f, .min_lr = 0.5f, .decay_steps = 1});
  EXPECT_FLOAT_EQ(schedule.lr(0), 0.5f);
  EXPECT_FLOAT_EQ(schedule.lr(1), 0.5f);
  EXPECT_FLOAT_EQ(schedule.lr(2), 0.5f);
}

TEST(WarmupCosine, DecayIsMonotonic) {
  const optim::WarmupCosine schedule(
      {.max_lr = 3e-4f, .min_lr = 3e-5f, .warmup_steps = 10, .decay_steps = 1000});
  for (std::int64_t step = 1; step <= 10; ++step) {
    EXPECT_GT(schedule.lr(step), schedule.lr(step - 1)) << "step " << step;
  }
  for (std::int64_t step = 11; step <= 1001; ++step) {
    EXPECT_LE(schedule.lr(step), schedule.lr(step - 1)) << "step " << step;
  }
}

}  // namespace
