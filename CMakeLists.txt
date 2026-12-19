cmake_minimum_required(VERSION 3.24)

project(flashgrad VERSION 0.1.0 LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(FLASHGRAD_BUILD_TESTS    "Build unit tests"                                ON)
option(FLASHGRAD_BUILD_EXAMPLES "Build example executables"                       ON)
option(FLASHGRAD_BUILD_BENCHMARKS "Build benchmark executables"                   ON)
option(FLASHGRAD_SYNC_KERNELS   "Synchronize after every kernel launch (debug)"   OFF)
option(FLASHGRAD_WERROR         "Treat host compiler warnings as errors"          ON)
option(FLASHGRAD_DOWNLOAD_MNIST "Download the MNIST dataset when building"        ON)
set(FLASHGRAD_MNIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/datasets/mnist" CACHE PATH
    "Directory of the unpacked MNIST files (used by the examples and benchmarks)")
option(FLASHGRAD_DOWNLOAD_SHAKESPEARE "Download Tiny Shakespeare when building"   ON)
set(FLASHGRAD_SHAKESPEARE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/datasets/shakespeare" CACHE PATH
    "Directory of Tiny Shakespeare's input.txt (used by the shakespeare_gpt example)")
option(FLASHGRAD_SENTENCEPIECE  "Fetch SentencePiece for the BPE tokenizer of shakespeare_gpt" ON)

# ---------------------------------------------------------------------------
# Language standards
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# RTX 3090 = sm_86. Override with -DCMAKE_CUDA_ARCHITECTURES=... for other GPUs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Shared compile settings (applied to every flashgrad target)
# ---------------------------------------------------------------------------
add_library(flashgrad_options INTERFACE)
target_compile_options(flashgrad_options INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${FLASHGRAD_WERROR}>>:-Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  # Keep source-line info in device code so Nsight Compute can map SASS to source.
  # (-G in Debug already includes full device debug info.)
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)
if(FLASHGRAD_SYNC_KERNELS)
  target_compile_definitions(flashgrad_options INTERFACE FLASHGRAD_SYNC_KERNELS=1)
endif()

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
add_library(flashgrad
  src/autograd/engine.cpp
  src/autograd/function.cpp
  src/autograd/grad_mode.cpp
  src/autograd/node.cpp
  src/autograd/tensor_autograd.cpp
  src/core/allocator.cpp
  src/core/device.cpp
  src/core/dtype.cpp
  src/core/error.cpp
  src/core/factory.cpp
  src/core/ops.cpp
  src/core/print.cpp
  src/core/random.cpp
  src/core/shape.cpp
  src/core/storage.cpp
  src/core/tensor.cpp
  src/core/tensor_view.cpp
  src/cpu/ops.cpp
  src/cuda/adam.cu
  src/cuda/caching_allocator.cpp
  src/cuda/elementwise.cu
  src/cuda/embedding.cu
  src/cuda/im2col.cu
  src/cuda/layer_norm.cu
  src/cuda/matmul.cu
  src/cuda/memory.cpp
  src/cuda/reduce.cu
  src/cuda/runtime.cpp
  src/cuda/rms_norm.cu
  src/cuda/softmax.cu
  src/cuda/smoke.cu
  src/cuda/stream.cpp
  src/data/dataloader.cpp
  src/data/dataset.cpp
  src/nn/activation.cpp
  src/nn/attention.cpp
  src/nn/clip_grad.cpp
  src/nn/conv.cpp
  src/nn/dropout.cpp
  src/nn/embedding.cpp
  src/nn/functional.cpp
  src/nn/gpt.cpp
  src/nn/init.cpp
  src/nn/layer_norm.cpp
  src/nn/linear.cpp
  src/nn/loss.cpp
  src/nn/module.cpp
  src/nn/rms_norm.cpp
  src/nn/sequential.cpp
  src/nn/serialization.cpp
  src/nn/transformer.cpp
  src/optim/adam.cpp
  src/optim/lr_schedule.cpp
  src/optim/muon.cpp
  src/optim/optimizer.cpp
  src/optim/sgd.cpp
)
add_library(flashgrad::flashgrad ALIAS flashgrad)

target_include_directories(flashgrad
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src  # internal headers: core/, cpu/, cuda/
)
target_link_libraries(flashgrad
  PUBLIC  CUDA::cudart Threads::Threads
  PRIVATE flashgrad_options
)
set_target_properties(flashgrad PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(flashgrad PUBLIC
  FLASHGRAD_VERSION_STRING="${PROJECT_VERSION}"
)

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
# Fetched as part of every build (a no-op once the files are there). Kept in the source tree,
# git-ignored, so all build directories share one copy.
if(FLASHGRAD_DOWNLOAD_MNIST)
  add_custom_target(mnist ALL
    COMMAND ${CMAKE_COMMAND} -DMNIST_DIR=${FLASHGRAD_MNIST_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DownloadMnist.cmake
    VERBATIM
  )
endif()
if(FLASHGRAD_DOWNLOAD_SHAKESPEARE)
  add_custom_target(shakespeare ALL
    COMMAND ${CMAKE_COMMAND} -DSHAKESPEARE_DIR=${FLASHGRAD_SHAKESPEARE_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DownloadShakespeare.cmake
    VERBATIM
  )
endif()

# ---------------------------------------------------------------------------
# Subprojects
# ---------------------------------------------------------------------------
if(FLASHGRAD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(FLASHGRAD_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(FLASHGRAD_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
