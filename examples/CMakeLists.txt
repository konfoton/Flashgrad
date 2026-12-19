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

# Trains a GPT on Tiny Shakespeare with a character or BPE tokenizer. SentencePiece (the BPE
# trainer) is a dependency of this example only, never of the library.
add_executable(shakespeare_gpt shakespeare_gpt.cpp)
target_link_libraries(shakespeare_gpt PRIVATE flashgrad::flashgrad flashgrad_options)
target_compile_definitions(shakespeare_gpt PRIVATE
  FLASHGRAD_SHAKESPEARE_PATH="${FLASHGRAD_SHAKESPEARE_DIR}/input.txt")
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
  # Its targets don't export their include directory. SYSTEM keeps our -Werror flags away from
  # its headers.
  target_include_directories(shakespeare_gpt SYSTEM PRIVATE ${sentencepiece_SOURCE_DIR}/src)
  target_link_libraries(shakespeare_gpt PRIVATE sentencepiece_train-static sentencepiece-static)
  target_compile_definitions(shakespeare_gpt PRIVATE FLASHGRAD_HAS_SENTENCEPIECE=1)
endif()
