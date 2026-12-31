add_executable(mnist_mlp mnist_mlp.cpp)
target_link_libraries(mnist_mlp PRIVATE flashgrad::flashgrad flashgrad_options)
target_compile_definitions(mnist_mlp PRIVATE FLASHGRAD_MNIST_DIR="${FLASHGRAD_MNIST_DIR}")

add_executable(adam_step adam_step.cpp)
target_link_libraries(adam_step PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(bench_im2col im2col.cpp)
target_link_libraries(bench_im2col PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(bench_all_reduce all_reduce.cpp)
target_link_libraries(bench_all_reduce PRIVATE flashgrad::flashgrad flashgrad_options)

add_executable(bench_attention attention.cpp)
target_link_libraries(bench_attention PRIVATE flashgrad::flashgrad flashgrad_options)
