# Flashgrad

A deep learning library written in C++ and CUDA: tensors, autograd, neural network
layers and optimizers, with hand-written GPU kernels.

## Requirements

- CUDA Toolkit 12.x or 13.x
- CMake ≥ 3.24
- GCC ≥ 11 (C++20)
- NVIDIA GPU, compute capability ≥ 7.0 (developed on RTX 3090, sm_86)

GoogleTest is downloaded automatically by CMake.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/examples/device_info
./build/examples/tensor_basics
./build/examples/ops_basics
./build/examples/autograd_basics
./build/examples/mlp_basics
./build/examples/streams_basics
```

Debug build (device debug info + synchronize after every kernel launch, so CUDA
errors are reported at the kernel that caused them):

```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DFLASHGRAD_SYNC_KERNELS=ON
cmake --build build-debug -j
```

### CMake options

| Option | Default | Description |
| --- | --- | --- |
| `CMAKE_CUDA_ARCHITECTURES` | `86` | Target GPU architecture(s) |
| `FLASHGRAD_BUILD_TESTS` | `ON` | Build GoogleTest suite |
| `FLASHGRAD_BUILD_EXAMPLES` | `ON` | Build example programs |
| `FLASHGRAD_BUILD_BENCHMARKS` | `ON` | Build benchmark programs |
| `FLASHGRAD_SYNC_KERNELS` | `OFF` | `cudaDeviceSynchronize` after each kernel |
| `FLASHGRAD_WERROR` | `ON` | Treat host compiler warnings as errors |
| `FLASHGRAD_DOWNLOAD_MNIST` | `ON` | Download MNIST into `FLASHGRAD_MNIST_DIR` when building (skipped with a warning when offline) |
| `FLASHGRAD_MNIST_DIR` | `datasets/mnist` | Where the unpacked MNIST files live |
| `FLASHGRAD_DOWNLOAD_SHAKESPEARE` | `ON` | Download Tiny Shakespeare into `FLASHGRAD_SHAKESPEARE_DIR` when building |
| `FLASHGRAD_SHAKESPEARE_DIR` | `datasets/shakespeare` | Where Tiny Shakespeare's `input.txt` lives |
| `FLASHGRAD_SENTENCEPIECE` | `ON` | Fetch SentencePiece for the BPE tokenizer of `shakespeare_gpt` (only that example uses it) |

## Training a GPT on Tiny Shakespeare

`examples/shakespeare_gpt.cpp` trains the library's GPT on Tiny Shakespeare with nanoGPT's
`shakespeare_char` settings (6 layers, 6 heads, width 384, context 256, batch 64, AdamW,
warmup + cosine schedule, gradient clipping at 1.0; no dropout yet):

```bash
./build/examples/shakespeare_gpt                                  # characters (65 tokens)
./build/examples/shakespeare_gpt --tokenizer=bpe --vocab-size=1024 --out=bpe1024
./build/examples/shakespeare_gpt --max-iters=0 --init-from=shakespeare_out/best.ckpt  # eval + sample
./build/examples/shakespeare_gpt --help
```

The text is split by characters (first 90% train, last 10% validation) before tokenizing, and
the BPE vocabulary is learned from the training part only. Runs are compared by **validation
bits per character** over the whole validation split, which doesn't depend on the tokenizer:
summed negative log-likelihood of the predicted tokens / the characters they stand for / ln 2.
nanoGPT's char model (with dropout 0.2) reaches 1.47 nats/char, about 2.12 bits/char.
Each run writes `train.csv`, `eval.csv`, `best.ckpt`, `sample.txt` (and `tokenizer.model` for
BPE) into `--out`. The tokenizer part runs without a GPU, so tokenizers can be compared anywhere.

## Usage

```cpp
#include "flashgrad/flashgrad.h"
namespace fg = flashgrad;

fg::Tensor a = fg::randn({64, 128});                  // float32, created on the CPU
fg::Tensor row = a[0];                                // views share storage
fg::Tensor cols = a.slice(1, 0, 128, 2);              // every other column, no copy
fg::Tensor d = a.t().contiguous().cuda();             // copy to the GPU
std::vector<float> host = d.to_vector();              // copies back to the host

fg::Tensor x = fg::randn({32, 10}).cuda();
fg::Tensor y = fg::sigmoid(x * 2.0f + fg::ones({10}).cuda());  // broadcasts [10]
fg::Tensor s = fg::sum(y, 1);                         // [32], reduced on the GPU

// Autograd: leaves that require grad get their gradients from backward().
fg::Tensor w = fg::randn({10, 3}, {.device = fg::Device::cuda()}).requires_grad_();
fg::Tensor loss = fg::mean(fg::relu(fg::matmul(x, w)));
loss.backward();                                      // w.grad() is [10, 3]
{
  fg::NoGradGuard no_grad;                            // updates aren't recorded
  w.sub_(w.grad() * 0.1f);
}
```

Tensors are strided views (shape, strides, offset) into reference-counted storage, like
PyTorch, and are all float32 for now. CPU tensors hold host data (creation, printing,
transfers); all math ops run as CUDA kernels. Phase 2 so far has elementwise ops (neg, relu,
exp, log, sigmoid, reciprocal, add, sub, mul, div, maximum, lt, eq, with broadcasting and
`+ - * /` operators, scalars included), reductions over one dimension (sum, prod, max), log_softmax
and a shared-memory tiled matmul with register tiles and float4 loads;
inputs are padded to rows of a multiple of 4 floats when needed; see `include/flashgrad/core/ops.h`.
Convolutions are im2col (the sliding windows of an image as the rows of a matrix, with its
gather-based backward col2im) followed by one matmul; see `nn::Conv2d`.

## Debugging and profiling

GPU memory goes through a caching allocator: freed blocks are kept and reused instead of
being returned with `cudaFree`, which waits for the whole GPU. `flashgrad::cuda::memory_stats()`
reports what is allocated and cached, and `FLASHGRAD_NO_CACHING=1` turns caching off, which
compute-sanitizer needs to see out-of-bounds accesses inside cached blocks.

```bash
FLASHGRAD_NO_CACHING=1 compute-sanitizer --tool memcheck ./build-debug/tests/flashgrad_tests
nsys profile -o timeline ./build/examples/<program>
ncu --set full -o kernels ./build/examples/<program>
```

Kernel benchmarks are in `benchmarks/`, e.g. `./build/benchmarks/bench_im2col` times im2col and
its backward on a CIFAR-sized input and reports the effective memory bandwidth.

## Layout

```
include/flashgrad/   public headers
  autograd/          grad mode, graph nodes
  core/              error handling, dtype, device, storage, tensor, ops
  cuda/              CUDA runtime helpers, error checks, timers, allocator
  data/              datasets (TensorDataset, TokenWindowDataset) and the DataLoader
  nn/                modules (Module, Linear, Conv2d, Sequential, MLP, activations, Dropout,
                     Embedding, LayerNorm, RMSNorm, attention, GPT), losses, gradient
                     clipping, checkpoints (save_parameters / load_parameters)
  optim/             optimizers (SGD, Adam/AdamW, Muon), warmup-cosine learning-rate schedule
src/
  autograd/          recording, backward engine
  core/              core implementation
  cpu/               host-side copy/fill for CPU tensors
  cuda/              CUDA kernels (.cu)
  data/              datasets and the DataLoader (host only)
  nn/                nn modules and losses
  optim/             optimizers
tests/               GoogleTest unit tests
examples/            small programs using the library
benchmarks/          kernel benchmarks
```

## Roadmap

- [x] Phase 0 — build system, error handling, CUDA helpers, tests
- [x] Phase 1 — Tensor core (storage, strides, views, host/device copies)
- [x] Phase 2 — CUDA kernels (elementwise, reductions, matmul, softmax)
- [x] Phase 3 — caching allocator
- [x] Phase 4 — autograd
- [x] Phase 5 — `nn` modules
- [x] Phase 6 — optimizers, data loading (MNIST)
- [ ] Phase 7 — Conv2d, fused kernels (CIFAR-10)
- [ ] Phase 8 — FlashAttention, mixed precision, tiny GPT
- [ ] Phase 9 — benchmarks
- [ ] Phase 10 — Python bindings (optional)
