add_executable(device_info device_info.cpp)
target_link_libraries(device_info PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(tensor_basics tensor_basics.cpp)
target_link_libraries(tensor_basics PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(ops_basics ops_basics.cpp)
target_link_libraries(ops_basics PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(autograd_basics autograd_basics.cpp)
target_link_libraries(autograd_basics PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(dataloader_basics dataloader_basics.cpp)
target_link_libraries(dataloader_basics PRIVATE flashgrad::flashgrad flashgrad_options)
target_compile_definitions(dataloader_basics PRIVATE FLASHGRAD_MNIST_DIR="${FLASHGRAD_MNIST_DIR}")

add_executable(mlp_basics mlp_basics.cpp)
target_link_libraries(mlp_basics PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(streams_basics streams_basics.cpp)
target_link_libraries(streams_basics PRIVATE flashgrad::flashgrad flashgrad_options)

# Trains a GPT on TinyStories with a BPE tokenizer, data-parallel over several GPUs. SentencePiece
# (the BPE trainer) is a dependency of this example only, never of the library; without it the
# example isn't built.
if(FLASHGRAD_SENTENCEPIECE)
  include(FetchContent)
  FetchContent_Declare(
    sentencepiece
    URL https://github.com/google/sentencepiece/archive/refs/tags/v0.2.0.tar.gz
    URL_HASH SHA256=9970f0a0afee1648890293321665e5b2efa04eaec9f1671fcf8048f456f5bb86
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
  set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
  # SentencePiece asks for CMake 3.1, which CMake 4 refuses without this; older CMake ignores it.
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
  FetchContent_MakeAvailable(sentencepiece)

  add_executable(tinystories_gpt tinystories_gpt.cpp)
  target_link_libraries(tinystories_gpt PRIVATE flashgrad::flashgrad flashgrad_options
                        sentencepiece_train-static sentencepiece-static)
  # Its targets don't export their include directory. SYSTEM keeps our -Werror flags away from
  # its headers.
  target_include_directories(tinystories_gpt SYSTEM PRIVATE ${sentencepiece_SOURCE_DIR}/src)
  target_compile_definitions(tinystories_gpt PRIVATE
    FLASHGRAD_TINYSTORIES_DIR="${FLASHGRAD_TINYSTORIES_DIR}")
endif()
