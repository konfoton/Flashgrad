include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(flashgrad_tests
  autograd/test_engine.cpp
  autograd/test_grad_attention.cpp
  autograd/test_grad_elementwise.cpp
  autograd/test_grad_embedding.cpp
  autograd/test_grad_im2col.cpp
  autograd/test_grad_layer_norm.cpp
  autograd/test_grad_rms_norm.cpp
  autograd/test_grad_matmul.cpp
  autograd/test_grad_mode.cpp
  autograd/test_grad_reduce.cpp
  autograd/test_grad_softmax.cpp
  autograd/test_grad_views.cpp
  autograd/test_gradcheck.cpp
  autograd/test_in_place.cpp
  autograd/test_tensor_autograd.cpp
  core/test_dtype_device.cpp
  core/test_error.cpp
  core/test_shape.cpp
  core/test_tensor.cpp
  core/test_views.cpp
  cuda/test_caching_allocator.cpp
  cuda/test_ops_elementwise.cpp
  cuda/test_ops_attention.cpp
  cuda/test_ops_embedding.cpp
  cuda/test_ops_fill.cpp
  cuda/test_ops_im2col.cpp
  cuda/test_ops_layer_norm.cpp
  cuda/test_ops_matmul.cpp
  cuda/test_ops_reduce.cpp
  cuda/test_ops_rms_norm.cpp
  cuda/test_ops_softmax.cpp
  cuda/test_runtime.cpp
  cuda/test_smoke.cpp
  cuda/test_stream.cpp
  cuda/test_tensor_cuda.cpp
  data/test_dataloader.cpp
  data/test_dataset.cpp
  distributed/test_communicator.cpp
  distributed/test_data_parallel.cpp
  nn/test_activation.cpp
  nn/test_attention.cpp
  nn/test_clip_grad.cpp
  nn/test_conv.cpp
  nn/test_dropout.cpp
  nn/test_embedding.cpp
  nn/test_functional.cpp
  nn/test_gpt.cpp
  nn/test_layer_norm.cpp
  nn/test_linear.cpp
  nn/test_loss.cpp
  nn/test_module.cpp
  nn/test_rms_norm.cpp
  nn/test_sequential.cpp
  nn/test_serialization.cpp
  nn/test_transformer.cpp
  optim/test_adam.cpp
  optim/test_lr_schedule.cpp
  optim/test_muon.cpp
  optim/test_sgd.cpp
)
target_include_directories(flashgrad_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flashgrad_tests PRIVATE
  flashgrad::flashgrad
  flashgrad_options
  GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(flashgrad_tests DISCOVERY_MODE PRE_TEST)
# The whole suite again with the caching allocator off, so every free goes to cudaFree.
gtest_discover_tests(flashgrad_tests DISCOVERY_MODE PRE_TEST
  TEST_PREFIX "no_caching."
  PROPERTIES ENVIRONMENT "FLASHGRAD_NO_CACHING=1"
)
