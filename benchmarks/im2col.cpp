// Times flashgrad::im2col on a CIFAR-sized convolution input and reports the effective memory
// bandwidth: (bytes of x read + bytes of cols written) / time. For a closer look, run it under
// Nsight Compute (see the README).
//
//   bench_im2col                                 batch 128, 32 channels, 32x32, k=3, s=1, p=1
//   bench_im2col <batch> <channels> <size> <k> <stride> <padding>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;

int main(int argc, char** argv) {
  if (!fg::cuda::is_available()) {
    std::cout << "no CUDA device available, skipping\n";
    return 0;
  }
  std::int64_t batch = 128, channels = 32, size = 32, k = 3, stride = 1, padding = 1;
  if (argc == 7) {
    batch = std::atoll(argv[1]);
    channels = std::atoll(argv[2]);
    size = std::atoll(argv[3]);
    k = std::atoll(argv[4]);
    stride = std::atoll(argv[5]);
    padding = std::atoll(argv[6]);
  } else if (argc != 1) {
    std::cerr << "usage: " << argv[0] << " [<batch> <channels> <size> <k> <stride> <padding>]\n";
    return 1;
  }

  fg::manual_seed(0);
  const fg::Tensor x = fg::randn({batch, channels, size, size}, {.device = fg::Device::cuda()});
  constexpr int kWarmup = 3;
  constexpr int kIterations = 20;
  for (int i = 0; i < kWarmup; ++i) fg::im2col(x, k, stride, padding);
  fg::cuda::synchronize();

  const auto start = std::chrono::steady_clock::now();
  fg::Tensor cols;
  for (int i = 0; i < kIterations; ++i) cols = fg::im2col(x, k, stride, padding);
  fg::cuda::synchronize();  // launches are asynchronous: wait for the GPU before stopping
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - start;

  const double ms = elapsed.count() / kIterations;
  const double bytes = static_cast<double>(x.nbytes() + cols.nbytes());
  std::cout << "x    " << fg::describe(x) << ", " << static_cast<double>(x.nbytes()) / 1e6
            << " MB\n"
            << "cols " << fg::describe(cols) << ", " << static_cast<double>(cols.nbytes()) / 1e6
            << " MB\n"
            << "im2col: " << ms << " ms per call, " << bytes / (ms * 1e-3) / 1e9
            << " GB/s effective (x read once + cols written)\n";

  // Backward (col2im) through autograd, timed as forward + backward minus the forward above.
  // It also includes copying the first gradient into x.grad, a small extra cost.
  const fg::Tensor leaf = x.detach().requires_grad_();
  const fg::Tensor grad = fg::ones(cols.shape(), x.options());
  for (int i = 0; i < kWarmup; ++i) fg::im2col(leaf, k, stride, padding).backward(grad);
  fg::cuda::synchronize();
  const auto start_both = std::chrono::steady_clock::now();
  for (int i = 0; i < kIterations; ++i) {
    leaf.set_grad(fg::Tensor());
    fg::im2col(leaf, k, stride, padding).backward(grad);
  }
  fg::cuda::synchronize();
  const std::chrono::duration<double, std::milli> elapsed_both =
      std::chrono::steady_clock::now() - start_both;
  const double backward_ms = elapsed_both.count() / kIterations - ms;
  std::cout << "col2im (backward): " << backward_ms << " ms per call, "
            << bytes / (backward_ms * 1e-3) / 1e9
            << " GB/s effective (cols gradient read + x gradient written)\n";
  return 0;
}
