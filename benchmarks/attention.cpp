// Times causal scaled_dot_product_attention (the FlashAttention kernels) against the same
// attention composed of matmul, a mask and softmax, forward alone and forward + backward, with
// the peak GPU memory of the latter beyond the inputs.
//
//   bench_attention                                         batch 16, 6 heads, d = 64,
//                                                           T = 128, 256, ..., 2048
//   bench_attention <batch> <heads> <seq_len> <head_dim>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#include "flashgrad/cuda/timer.h"
#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;

namespace {

using Attention =
    std::function<fg::Tensor(const fg::Tensor& q, const fg::Tensor& k, const fg::Tensor& v)>;

constexpr int kWarmup = 3;
constexpr int kIterations = 20;

double mean_ms(const std::function<void()>& run) {
  for (int i = 0; i < kWarmup; ++i) run();
  fg::cuda::EventTimer timer;
  timer.start();
  for (int i = 0; i < kIterations; ++i) run();
  timer.stop();
  return static_cast<double>(timer.elapsed_ms()) / kIterations;
}

void bench(const char* name, const Attention& attention, const fg::Tensor& q, const fg::Tensor& k,
           const fg::Tensor& v, const fg::Tensor& grad) {
  const double forward = mean_ms([&] {
    const fg::NoGradGuard no_grad;
    attention(q, k, v);
  });
  for (const fg::Tensor& t : {q, k, v}) t.set_grad(fg::Tensor());
  const std::size_t before = fg::cuda::memory_stats().allocated_bytes;
  fg::cuda::reset_peak_stats();
  const double both = mean_ms([&] {
    for (const fg::Tensor& t : {q, k, v}) t.set_grad(fg::Tensor());
    attention(q, k, v).backward(grad);
  });
  const double peak_mb =
      static_cast<double>(fg::cuda::memory_stats().peak_allocated_bytes - before) / 1e6;
  for (const fg::Tensor& t : {q, k, v}) t.set_grad(fg::Tensor());
  std::cout << "  " << std::left << std::setw(9) << name << std::right << std::fixed
            << std::setprecision(3) << std::setw(10) << forward << " ms forward" << std::setw(10)
            << both << " ms forward + backward" << std::setprecision(0) << std::setw(8) << peak_mb
            << " MB peak\n";
}

void compare(std::int64_t batch, std::int64_t heads, std::int64_t len, std::int64_t d) {
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  const fg::Shape shape{batch, heads, len, d};
  const fg::Tensor q = fg::randn(shape, gpu).requires_grad_();
  const fg::Tensor k = fg::randn(shape, gpu).requires_grad_();
  const fg::Tensor v = fg::randn(shape, gpu).requires_grad_();
  const fg::Tensor grad = fg::randn(shape, gpu);
  std::vector<float> values(static_cast<std::size_t>(len * len));
  for (std::int64_t i = 0; i < len; ++i) {
    for (std::int64_t j = i + 1; j < len; ++j) {
      values[static_cast<std::size_t>(i * len + j)] = -std::numeric_limits<float>::infinity();
    }
  }
  const fg::Tensor mask = fg::tensor(values, {len, len}, fg::Device::cuda());

  std::cout << "B " << batch << ", H " << heads << ", T " << len << ", d " << d << "\n";
  bench(
      "composed",
      [&](const fg::Tensor& a, const fg::Tensor& b, const fg::Tensor& c) {
        const fg::Tensor scores =
            fg::matmul(a, b.transpose(2, 3)) / std::sqrt(static_cast<float>(d)) + mask;
        return fg::matmul(fg::nn::functional::softmax(scores, 3), c);
      },
      q, k, v, grad);
  bench(
      "flash",
      [](const fg::Tensor& a, const fg::Tensor& b, const fg::Tensor& c) {
        return fg::scaled_dot_product_attention(a, b, c, /*is_causal=*/true);
      },
      q, k, v, grad);
}

}  // namespace

int main(int argc, char** argv) {
  if (!fg::cuda::is_available()) {
    std::cout << "no CUDA device available, skipping\n";
    return 0;
  }
  fg::manual_seed(0);
  if (argc == 5) {
    compare(std::atoll(argv[1]), std::atoll(argv[2]), std::atoll(argv[3]), std::atoll(argv[4]));
  } else if (argc == 1) {
    for (const std::int64_t len : {128, 256, 512, 1024, 2048}) compare(16, 6, len, 64);
  } else {
    std::cerr << "usage: " << argv[0] << " [<batch> <heads> <seq_len> <head_dim>]\n";
    return 1;
  }
  return 0;
}
