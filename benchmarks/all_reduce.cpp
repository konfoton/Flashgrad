// Ring all-reduce (distributed::Communicator) against message size.
//
//   bench_all_reduce                    one rank per GPU; 4 ranks simulated on cuda:0 if there's
//                                       only one GPU
//   bench_all_reduce <ranks>            <ranks> ranks, spread round-robin over the GPUs
//   bench_all_reduce <ranks> staged     the same with the staged transport (copy engines)
//
// For every message size (floats per rank) it reports the GPU time per all-reduce, the
// algorithm bandwidth (bytes per rank / time) and the bus bandwidth, algbw * 2 (N - 1) / N:
// the data each rank sends and receives, comparable with a link's peak bandwidth (as
// nccl-tests reports it). Small messages show the latency of the 2 (N - 1) ring steps, large
// ones the bandwidth. With ranks simulated on one GPU every transfer stays in its memory, so
// the numbers measure the algorithm's overhead and the memory bandwidth, not a link.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "flashgrad/cuda/timer.h"
#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;
namespace dist = flashgrad::distributed;

namespace {

std::string format_bytes(double bytes) {
  const char* units[] = {"B", "KB", "MB", "GB"};
  int unit = 0;
  while (bytes >= 1024.0 && unit < 3) {
    bytes /= 1024.0;
    ++unit;
  }
  std::ostringstream oss;
  oss << bytes << " " << units[unit];
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (!fg::cuda::is_available()) {
    std::cout << "bench_all_reduce: no CUDA device, skipping\n";
    return 0;
  }
  const int gpus = fg::cuda::device_count();
  const int ranks = argc > 1 ? std::stoi(argv[1]) : (gpus > 1 ? gpus : 4);
  const bool staged = argc > 2 && std::string(argv[2]) == "staged";
  if (ranks < 1) {
    std::cerr << "bench_all_reduce: needs at least one rank\n";
    return EXIT_FAILURE;
  }

  std::vector<fg::Device> devices;
  for (int r = 0; r < ranks; ++r) devices.push_back(fg::Device::cuda(r % gpus));
  dist::Communicator comm(devices,
                          {.transport = staged ? dist::Transport::Staged : dist::Transport::Auto});
  int direct = 0;
  for (int r = 0; r < ranks; ++r) direct += comm.direct(r) ? 1 : 0;
  std::cout << ranks << " ranks on " << std::min(ranks, gpus) << " GPU(s); " << direct
            << " read their predecessor directly, " << ranks - direct << " through staging\n\n";

  const double bus_factor = 2.0 * (ranks - 1) / ranks;
  std::cout << std::setw(10) << "size" << std::setw(14) << "time (us)" << std::setw(16)
            << "algbw (GB/s)" << std::setw(16) << "busbw (GB/s)" << "\n";
  for (std::int64_t n = std::int64_t{1} << 10; n <= std::int64_t{1} << 26; n *= 4) {
    std::vector<fg::Tensor> tensors;
    for (const fg::Device& device : devices) {
      tensors.push_back(fg::zeros({n}, {.device = device}));
    }
    const int iterations = n < (std::int64_t{1} << 18) ? 100 : 20;
    for (int i = 0; i < 3; ++i) comm.all_reduce(tensors);  // warm-up, caches the buffers
    for (const fg::Device& device : devices) fg::cuda::current_stream(device.index()).synchronize();

    // Every device is idle now, so the start event on cuda:0 marks the start for all ranks.
    const fg::cuda::Stream timed = fg::cuda::current_stream(0);
    fg::cuda::EventTimer timer(timed.handle());
    timer.start();
    for (int i = 0; i < iterations; ++i) comm.all_reduce(tensors);
    for (int r = 0; r < ranks; ++r) timed.wait(comm.stream(r));
    timer.stop();

    const double us = 1000.0 * timer.elapsed_ms() / iterations;
    const double bytes = 4.0 * static_cast<double>(n);
    const double algbw = bytes / (us * 1e3);  // bytes per us / 1e3 = GB/s
    std::cout << std::setw(10) << format_bytes(bytes) << std::setw(14) << std::fixed
              << std::setprecision(1) << us << std::setw(16) << std::setprecision(2) << algbw
              << std::setw(16) << algbw * bus_factor << "\n"
              << std::defaultfloat << std::setprecision(6);
  }
  return EXIT_SUCCESS;
}
