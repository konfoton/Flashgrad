# Flashgrad

A deep learning library written from scratch in C++20 and CUDA, in the spirit of PyTorch:
strided tensors, autograd, `nn` modules, optimizers and a data loader. Every math op is a
hand-written CUDA kernel, up to FlashAttention-2 and ring collectives across GPUs. No cuBLAS,
no cuDNN.

```cpp
#include "flashgrad/flashgrad.h"
namespace fg = flashgrad;

const fg::Device gpu = fg::Device::cuda();
fg::nn::MLP model({784, 256, 10}, {.device = gpu});
fg::optim::Adam optimizer(model.parameters(), {.lr = 1e-3f});

for (const auto& [x, y] : loader) {  // fg::data::DataLoader with .device = gpu
  const fg::Tensor loss = fg::nn::cross_entropy(model(x), y);
  optimizer.zero_grad();
  loss.backward();
  optimizer.step();
}
```

## What's in it

| Area | Contents |
| --- | --- |
| **Tensors** | strided views (shape, strides, offset) into shared storage, broadcasting, float32. CPU tensors hold host data; all math runs on the GPU |
| **Kernels** | elementwise ops, reductions, `log_softmax`, `layer_norm`, `rms_norm`, tiled `matmul` / `bmm`, `scaled_dot_product_attention` (FlashAttention-2, forward and backward), `embedding`, `im2col` |
| **Autograd** | reverse mode, `NoGradGuard`; in-place ops are refused on tensors that require grad |
| **`nn`** | `Module`, `Linear`, `Conv2d`, `Sequential`, `MLP`, activations (ReLU, GELU, SiLU, Tanh, Sigmoid, LeakyReLU, Softmax), `Dropout`, `Embedding`, `LayerNorm`, `RMSNorm`, `CausalSelfAttention`, `Block`, `GPT`; `cross_entropy` and `mse_loss`; `clip_grad_norm_`; `save_parameters` / `load_parameters` (checkpoints) |
| **`optim`** | `SGD`, `Adam` / AdamW (one fused kernel for all parameters), `Muon`; `set_lr` and the `WarmupCosine` schedule |
| **`data`** | `Dataset`, `TensorDataset`, `TokenWindowDataset` (windows of a token stream for language models), `DataLoader`: batches built by worker threads, copied to the GPU ahead of time through pinned memory on a copy stream |
| **CUDA runtime** | caching allocator (blocks cached per stream), stream pool, events, `EventTimer` |
| **`distributed`** | `Communicator`: ring all-reduce, reduce-scatter, all-gather and broadcast across GPUs with its own kernels; `DataParallel`: replicas of a model kept in sync (parameter broadcast, gradient averaging in buckets) |

All ops and headers are listed in `include/flashgrad/`, starting from `core/ops.h`.

## Requirements

- NVIDIA GPU, compute capability 7.0 or newer (developed on an RTX 3090, `sm_86`)
- CUDA Toolkit 12.x or 13.x
- CMake 3.24 or newer
- GCC 11 or newer (C++20)

CMake downloads GoogleTest itself.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`ctest` runs the suite twice: as it is, and with the caching allocator turned off (tests
prefixed `no_caching.`). To run part of it:

```bash
./build/tests/flashgrad_tests --gtest_filter='Communicator*'
```

For another GPU, set its architecture, e.g. `-DCMAKE_CUDA_ARCHITECTURES=80` for an A100.

The build also downloads MNIST into `datasets/mnist` (git-ignored) for the MNIST examples.

### CMake options

| Option | Default | Description |
| --- | --- | --- |
| `CMAKE_CUDA_ARCHITECTURES` | `86` | Target GPU architecture(s) |
| `FLASHGRAD_BUILD_TESTS` | `ON` | Build the GoogleTest suite |
| `FLASHGRAD_BUILD_EXAMPLES` | `ON` | Build the examples |
| `FLASHGRAD_BUILD_BENCHMARKS` | `ON` | Build the benchmarks |
| `FLASHGRAD_SYNC_KERNELS` | `OFF` | Synchronize after every kernel launch (debugging) |
| `FLASHGRAD_WERROR` | `ON` | Treat host compiler warnings as errors |
| `FLASHGRAD_DOWNLOAD_MNIST` | `ON` | Download MNIST when building (skipped with a warning when offline) |
| `FLASHGRAD_MNIST_DIR` | `datasets/mnist` | Where the unpacked MNIST files live |
| `FLASHGRAD_SENTENCEPIECE` | `ON` | Fetch SentencePiece for the BPE tokenizer of `tinystories_gpt` (only that example uses it; off skips the example) |
| `FLASHGRAD_TINYSTORIES_DIR` | `datasets/tinystories` | Where `tinystories_gpt` looks for TinyStories (not downloaded by the build) |

## Examples

Small programs in `examples/`, each a short tour of one part of the library:

| Program | Shows |
| --- | --- |
| `device_info` | the visible GPUs and a quick sanity check |
| `tensor_basics` | factories, views without copies, host <-> device copies |
| `ops_basics` | kernels, broadcasting and reductions, composed into softmax and cross-entropy |
| `autograd_basics` | a two-layer network trained with autograd and hand-written SGD |
| `mlp_basics` | the same task with `nn` and `optim` |
| `dataloader_basics` | `Dataset` and `DataLoader`, then MNIST if it was downloaded |
| `streams_basics` | overlapping work on several CUDA streams, and the rules for doing it safely |
| `tinystories_gpt` | trains a GPT on TinyStories, data-parallel over several GPUs (see [Multiple GPUs](#multiple-gpus)) |

```bash
./build/examples/device_info
```

## Benchmarks

Timed with CUDA events (`cuda::EventTimer`), in `benchmarks/`:

| Program | Measures |
| --- | --- |
| `mnist_mlp` | trains an MLP on MNIST end to end (fails below 97% test accuracy) |
| `adam_step` | the fused Adam kernel against one elementwise op at a time, on GPT-sized parameters |
| `bench_attention` | FlashAttention against attention built from matmul and softmax: time and peak memory |
| `bench_im2col` | im2col and its backward on a CIFAR-sized input, as memory bandwidth |
| `bench_all_reduce` | ring all-reduce bandwidth against message size (`bench_all_reduce <ranks> [staged]`) |

## Multiple GPUs

`distributed::Communicator` drives a group of GPUs from one host thread. Every rank has its own
tensor, and the collectives run as a ring:

```cpp
fg::distributed::Communicator comm({fg::Device::cuda(0), fg::Device::cuda(1)});
comm.all_reduce({grad0, grad1});  // grad0 (cuda:0) and grad1 (cuda:1) now hold the sum
```

A rank reads its neighbour's memory directly when the GPUs have peer access (NVLink, or PCIe on
cards that allow it), otherwise through a staging copy. Several ranks can share one GPU, which
tests multi-GPU code on a single card.

`distributed::DataParallel` builds data-parallel training on top: one replica of the model per
GPU, all driven by the same thread, with the gradients averaged after every step:

```cpp
fg::distributed::DataParallel dp(comm, parameters);  // parameters[r]: rank r's replica
dp.broadcast_parameters();                           // every replica starts like rank 0
// per step: forward + backward on every rank, then
dp.average_gradients();                              // every rank holds the mean gradient
```

### Training a GPT on TinyStories

`examples/tinystories_gpt.cpp` trains a GPT of about 23M parameters (6 layers, 8 heads, width 512,
context 512, BPE vocabulary of 8192) on TinyStories, short stories in simple English, on all
visible GPUs. The data (2.2 GB) isn't downloaded by the build:

```bash
url=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main
mkdir -p datasets/tinystories && cd datasets/tinystories
for f in train valid; do curl -LO $url/TinyStoriesV2-GPT4-$f.txt; done
cd ../.. && ./build/examples/tinystories_gpt --prepare-only=1   # tokenizer + tokens, CPU only
./build/examples/tinystories_gpt                                 # one rank per GPU
./build/examples/tinystories_gpt --help
```

The first run learns the vocabulary from a sample of the stories and caches the encoded tokens in
`--out`. Each rank trains on its own shard of the tokens; a step is `--grad-accum` micro-batches
of `--micro-batch` windows per rank. Evaluation is split between the ranks and reports the loss
per token and bits per byte, checks that the replicas are still identical, and appends a story
that starts with "Once upon a time" to `samples.txt`, so the stories can be followed as training
goes on. `train.csv`, `eval.csv` and the checkpoints `best.ckpt` / `last.ckpt` go to `--out` too.

## Debugging and profiling

Debug build with device debug info, synchronizing after every kernel so a CUDA error is
reported at the kernel that caused it:

```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DFLASHGRAD_SYNC_KERNELS=ON
cmake --build build-debug -j
```

GPU memory goes through a caching allocator, which keeps freed blocks for reuse instead of
calling `cudaFree`, since that waits for the whole GPU. `cuda::memory_stats()` reports what is
allocated and cached. `FLASHGRAD_NO_CACHING=1` turns caching off, so compute-sanitizer can see
out-of-bounds accesses inside cached blocks:

```bash
FLASHGRAD_NO_CACHING=1 compute-sanitizer --tool memcheck ./build-debug/tests/flashgrad_tests
nsys profile -o timeline ./build/examples/<program>
ncu --set full -o kernels ./build/benchmarks/<program>
```

Release builds keep line info in device code, so Nsight Compute maps kernels back to the source.

## Layout

```
include/flashgrad/   public headers
  autograd/          grad mode, graph nodes
  core/              errors, dtype, device, storage, tensor, ops
  cuda/              runtime helpers, error checks, streams, timers, allocator
  data/              Dataset, TensorDataset, TokenWindowDataset, DataLoader
  distributed/       Communicator (collectives across GPUs), DataParallel
  nn/                modules, attention, GPT, losses, gradient clipping, checkpoints
  optim/             SGD, Adam/AdamW, Muon, learning-rate schedules
src/
  autograd/          graph recording, backward engine
  core/              device-independent implementation
  cpu/               host-side copy and fill for CPU tensors (no math)
  cuda/              CUDA kernels (.cu)
  data/              datasets and the DataLoader (host only)
  distributed/       ring collectives, data parallelism
  nn/, optim/        modules, losses, optimizers
tests/               GoogleTest, mirroring src/; tests/reference.h has the host references
examples/            small programs that double as documentation
benchmarks/          kernel and training benchmarks
```

## Roadmap

- [x] Phase 0: build system, error handling, CUDA helpers, tests
- [x] Phase 1: tensor core (storage, strides, views, host <-> device copies)
- [x] Phase 2: CUDA kernels (elementwise, reductions, matmul, softmax)
- [x] Phase 3: caching allocator
- [x] Phase 4: autograd
- [x] Phase 5: `nn` modules
- [x] Phase 6: optimizers, data loading (MNIST)
- [ ] Phase 7: Conv2d, fused kernels (CIFAR-10). Done: `Conv2d` via im2col, fused Adam
- [ ] Phase 8: FlashAttention, mixed precision, tiny GPT. Done: FlashAttention-2, the GPT model
- [ ] Phase 9: benchmarks
- [ ] Phase 10: Python bindings (optional)

Outside the phases: CUDA streams with a copy-ahead DataLoader, and ring collectives across GPUs.
