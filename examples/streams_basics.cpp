// CUDA streams: independent chains of small matmuls run first one after another on the
// current stream, then each on its own stream from the pool, so the GPU can overlap them.
// Shows the three rules for multi-stream code:
//   1. a stream that reads what another stream wrote must wait for it (Stream::wait),
//   2. a tensor used on a stream other than its allocation stream needs cuda::record_stream,
//   3. the work is timed with events recorded on the stream that starts and joins it.
// Exits with an error if the two runs give different results. Needs a GPU.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;
namespace cuda = fg::cuda;

namespace {

constexpr std::int64_t kSize = 128;  // small: one chain leaves most of the GPU idle
constexpr int kChains = 8;
constexpr int kSteps = 50;

// kSteps dependent matmuls: each step needs the previous one, so a chain can't run in parallel
// with itself, only with other chains.
fg::Tensor chain(fg::Tensor x, const fg::Tensor& w) {
  for (int i = 0; i < kSteps; ++i) x = fg::relu(fg::matmul(x, w));
  return x;
}

// All chains on the current stream.
std::vector<fg::Tensor> run_serial(const std::vector<fg::Tensor>& xs,
                                   const std::vector<fg::Tensor>& ws) {
  std::vector<fg::Tensor> out;
  for (int k = 0; k < kChains; ++k) out.push_back(chain(xs[k], ws[k]));
  return out;
}

// Chain k on side stream k. Returns once the work is queued; the current stream waits for it.
std::vector<fg::Tensor> run_parallel(const std::vector<fg::Tensor>& xs,
                                     const std::vector<fg::Tensor>& ws) {
  const cuda::Stream main_stream = cuda::current_stream();
  std::vector<cuda::Stream> sides;
  for (int k = 0; k < kChains; ++k) sides.push_back(cuda::Stream::from_pool());

  std::vector<fg::Tensor> out(kChains);
  for (int k = 0; k < kChains; ++k) {
    const cuda::Stream& side = sides[k];
    // Rule 1: xs and ws were written on the main stream, and pool streams don't synchronize
    // with it on their own.
    side.wait(main_stream);
    {
      const cuda::StreamGuard guard(side);  // ops in this scope run on `side`
      out[k] = chain(xs[k], ws[k]);         // so out[k] is allocated on `side`
    }
    // Rule 2: xs and ws were allocated on the main stream but are read on `side`. Without
    // this, freeing them could let the main stream reuse their memory while `side` reads it.
    cuda::record_stream(xs[k], side);
    cuda::record_stream(ws[k], side);
  }
  for (int k = 0; k < kChains; ++k) {
    main_stream.wait(sides[k]);  // rule 1 again: the caller reads out[k] on the main stream
    cuda::record_stream(out[k], main_stream);  // rule 2 again, the other way round
  }
  return out;
}

// GPU time of `run` (from the current stream's point of view), after a warm-up call that fills
// the allocator's cache, so cudaMalloc isn't timed.
template <typename Run>
float time_ms(Run run, std::vector<fg::Tensor>& result) {
  result = run();
  cuda::Event start(/*enable_timing=*/true), stop(/*enable_timing=*/true);
  start.record();
  result = run();
  stop.record();
  return start.elapsed_ms(stop);  // waits for `stop`
}

}  // namespace

int main() {
  if (!fg::cuda::is_available()) {
    std::cout << "no CUDA device available, skipping\n";
    return 0;
  }
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  fg::manual_seed(0);

  std::cout << "current stream is the default stream: " << std::boolalpha
            << cuda::current_stream().is_default() << "\n";

  // He-scaled weights.
  const float scale = std::sqrt(2.0f / kSize);
  std::vector<fg::Tensor> xs, ws;
  for (int k = 0; k < kChains; ++k) {
    xs.push_back(fg::randn({kSize, kSize}, gpu));
    ws.push_back(fg::randn({kSize, kSize}, gpu) * scale);
  }

  std::vector<fg::Tensor> serial, parallel;
  const float serial_ms = time_ms([&] { return run_serial(xs, ws); }, serial);
  const float parallel_ms = time_ms([&] { return run_parallel(xs, ws); }, parallel);
  std::cout << kChains << " chains of " << kSteps << " [" << kSize << ", " << kSize
            << "] matmuls\n"
            << "  one stream:           " << serial_ms << " ms\n"
            << "  one stream per chain: " << parallel_ms << " ms (" << serial_ms / parallel_ms
            << "x)\n";

  // Same kernels on the same inputs, so the results match exactly.
  for (int k = 0; k < kChains; ++k) {
    const float equal = fg::sum(fg::eq(serial[k], parallel[k])).item();
    if (equal != static_cast<float>(kSize * kSize)) {
      std::cerr << "chain " << k << ": results differ between the two runs\n";
      return 1;
    }
  }
  std::cout << "results match\n";
  return 0;
}
