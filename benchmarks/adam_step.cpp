// Fused vs unfused Adam step. The parameters are shaped like the blocks of a small GPT
// (d_model = 768): per block, four 768x768 and two 768x3072 matrices with their biases and two
// LayerNorm weights and biases, about 7.1M floats and 16 tensors per block.
//
//   adam_step              12 blocks (85M parameters)
//   adam_step <blocks>     another number of blocks
//
// Reports GPU time per step and the effective bandwidth of the fused kernel, counting the
// minimum traffic of 4 reads and 3 writes per element (the RTX 3090 peaks at ~936 GB/s).
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "flashgrad/cuda/timer.h"
#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;
namespace optim = flashgrad::optim;

namespace {

// Average GPU milliseconds of one step, after a few warm-up steps (which also allocate m, v).
float time_steps(const std::vector<fg::Tensor>& params, bool fused, int iterations) {
  optim::Adam adam(
      params, {.lr = 1e-3f, .weight_decay = 0.01f, .decoupled_weight_decay = true, .fused = fused});
  for (int i = 0; i < 3; ++i) adam.step();
  fg::cuda::EventTimer timer;
  timer.start();
  for (int i = 0; i < iterations; ++i) adam.step();
  timer.stop();
  return timer.elapsed_ms() / static_cast<float>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
  if (!fg::cuda::is_available()) {
    std::cout << "adam_step: no CUDA device, skipping\n";
    return 0;
  }
  const int blocks = argc > 1 ? std::stoi(argv[1]) : 12;
  const fg::Device gpu = fg::Device::cuda();
  const std::int64_t d = 768;
  const std::vector<fg::Shape> block_shapes = {
      {d, d},     {d},     {d, d},     {d}, {d, d}, {d}, {d, d}, {d},  // attention q, k, v, out
      {d, 4 * d}, {4 * d}, {4 * d, d}, {d},                            // MLP
      {d},        {d},     {d},        {d}};                           // two LayerNorms
  std::vector<fg::Tensor> params;
  std::int64_t numel = 0;
  for (int b = 0; b < blocks; ++b) {
    for (const fg::Shape& shape : block_shapes) {
      const fg::Tensor p = fg::randn(shape, {.device = gpu}).requires_grad_();
      p.set_grad(fg::randn(shape, {.device = gpu}));
      params.push_back(p);
      numel += p.numel();
    }
  }

  const int iterations = 50;
  const float unfused_ms = time_steps(params, false, iterations);
  const float fused_ms = time_steps(params, true, iterations);
  const double bytes = 7.0 * 4.0 * static_cast<double>(numel);
  std::cout << params.size() << " tensors, " << numel << " parameters\n"
            << "unfused: " << unfused_ms << " ms/step\n"
            << "fused:   " << fused_ms << " ms/step (" << bytes / (fused_ms * 1e6)
            << " GB/s effective)\n"
            << "speedup: " << unfused_ms / fused_ms << "x\n";
  return EXIT_SUCCESS;
}
