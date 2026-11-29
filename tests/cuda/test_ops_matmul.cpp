#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "reference.h"

namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
using fg::Tensor;

// Compares matmul(a, b) with the reference. float32 accumulation drifts with K.
void check(const Tensor& a, const Tensor& b) {
  const std::int64_t m = a.size(0), k = a.size(1), n = b.size(1);
  const std::vector<float> expected = ref::matmul(a.to_vector(), b.to_vector(), m, k, n);
  const Tensor out = fg::matmul(a, b);
  EXPECT_EQ(out.shape(), (fg::Shape{m, n}));
  EXPECT_TRUE(out.device().is_cuda());
  EXPECT_TRUE(out.is_contiguous());
  EXPECT_TRUE(ref::close(out.to_vector(), expected, 1e-5, 2e-6 * static_cast<double>(k)))
      << fg::describe(a) << " @ " << fg::describe(b);
}

TEST(MatmulOps, SizesAroundTiles) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 1;
  // Block tile is 64 x 64 with K steps of 8; float4 paths need K and N multiples of 4.
  for (const std::int64_t m : {1, 7, 64, 65, 130}) {
    for (const std::int64_t k : {1, 3, 4, 8, 9, 64, 100}) {
      for (const std::int64_t n : {1, 5, 8, 63, 64, 129}) {
        check(ref::random_cuda({m, k}, seed), ref::random_cuda({k, n}, seed + 1));
        seed += 2;
      }
    }
  }
}

TEST(MatmulOps, Large) {
  SKIP_IF_NO_CUDA();
  check(ref::random_cuda({300, 1024}, 10), ref::random_cuda({1024, 260}, 11));  // float4 paths
  check(ref::random_cuda({257, 513}, 12), ref::random_cuda({513, 255}, 13));    // scalar paths
  check(ref::random_cuda({3000, 8}, 14), ref::random_cuda({8, 300}, 15));       // many tiles
  check(ref::random_cuda({1, 5000}, 16), ref::random_cuda({5000, 1}, 17));      // dot product
}

TEST(MatmulOps, SmallExactValues) {
  SKIP_IF_NO_CUDA();
  const fg::Device gpu = fg::Device::cuda();
  const Tensor a = fg::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, gpu);
  const Tensor b = fg::tensor({7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f}, {3, 2}, gpu);
  EXPECT_EQ(fg::matmul(a, b).to_vector(), (std::vector<float>{58.0f, 64.0f, 139.0f, 154.0f}));
}

TEST(MatmulOps, TransposedInputs) {
  SKIP_IF_NO_CUDA();
  const Tensor a = ref::random_cuda({48, 70}, 20);
  const Tensor b = ref::random_cuda({36, 48}, 21);
  ASSERT_FALSE(a.t().is_contiguous());
  check(a.t(), b.t());                    // [70, 48] @ [48, 36]
  check(a.t(), ref::random_cuda({48, 32}, 22));
  check(ref::random_cuda({33, 36}, 23), b);
  check(b, a);
}

TEST(MatmulOps, StridedAndMisalignedInputs) {
  SKIP_IF_NO_CUDA();
  // Offset by one element: rows are unit-stride with stride % 4 == 0 but not 16-byte aligned.
  const Tensor a = ref::random_cuda({40, 69}, 30).slice(1, 1);
  const Tensor b = ref::random_cuda({68, 41}, 31).slice(1, 1);
  check(a, b);
  // Every other column and row.
  const Tensor c = ref::random_cuda({80, 64}, 32).slice(0, 0, 80, 2).slice(1, 0, 64, 2);
  const Tensor d = ref::random_cuda({64, 50}, 33).slice(0, 0, 64, 2);
  check(c, d);
  // Expanded rows and columns (stride 0).
  check(ref::random_cuda({1, 16}, 34).expand({20, 16}),
        ref::random_cuda({16, 1}, 35).expand({16, 12}));
}

TEST(MatmulOps, EmptyDims) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_EQ(fg::matmul(fg::empty({0, 5}, gpu), fg::ones({5, 3}, gpu)).shape(), (fg::Shape{0, 3}));
  EXPECT_EQ(fg::matmul(fg::ones({4, 5}, gpu), fg::empty({5, 0}, gpu)).shape(), (fg::Shape{4, 0}));
  // K == 0 gives zeros.
  const Tensor z = fg::matmul(fg::empty({70, 0}, gpu), fg::empty({0, 66}, gpu));
  EXPECT_TRUE(ref::close(z.to_vector(), std::vector<float>(70 * 66, 0.0f)));
}

TEST(MatmulOps, RejectsInvalidInputs) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_THROW(fg::matmul(fg::ones({2, 3}, gpu), fg::ones({4, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::matmul(fg::ones({3}, gpu), fg::ones({4}, gpu)), fg::Error);
  EXPECT_THROW(fg::matmul(fg::ones({2, 2, 3}, gpu), fg::ones({4, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::matmul(fg::ones({2, 2, 3}, gpu), fg::ones({3, 3, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::matmul(fg::ones({}, gpu), fg::ones({3, 2}, gpu)), fg::Error);  // 0-dim
  EXPECT_THROW(fg::matmul(fg::ones({2, 3}), fg::ones({3, 2})), fg::Error);  // CPU tensors
  EXPECT_THROW(fg::matmul(fg::ones({2, 3}, gpu), fg::ones({3, 2})), fg::Error);
}

// ---- matmul with vectors and batches (torch.matmul cases) ------------------------------

// Compares matmul(a, b) with ref::bmm on the inputs promoted and broadcast by hand: a vector
// `a` is a row, a vector `b` a column, and both are expanded to the full batch.
void check_nd(const Tensor& a, const Tensor& b, const fg::Shape& expected_shape) {
  const Tensor a_m = a.dim() == 1 ? a.unsqueeze(0) : a;
  const Tensor b_m = b.dim() == 1 ? b.unsqueeze(1) : b;
  const fg::Shape a_batch(a_m.shape().begin(), a_m.shape().end() - 2);
  const fg::Shape b_batch(b_m.shape().begin(), b_m.shape().end() - 2);
  const fg::Shape batch = fg::broadcast_shapes(a_batch, b_batch);
  const std::int64_t m = a_m.size(a_m.dim() - 2), k = a_m.size(a_m.dim() - 1);
  const std::int64_t n = b_m.size(b_m.dim() - 1);
  fg::Shape a_full = batch, b_full = batch;
  a_full.insert(a_full.end(), {m, k});
  b_full.insert(b_full.end(), {k, n});
  const std::vector<float> expected = ref::bmm(a_m.expand(a_full).to_vector(),
                                               b_m.expand(b_full).to_vector(),
                                               ref::count(batch), m, k, n);
  const Tensor out = fg::matmul(a, b);
  EXPECT_EQ(out.shape(), expected_shape) << fg::describe(a) << " @ " << fg::describe(b);
  EXPECT_TRUE(ref::close(out.to_vector(), expected, 1e-5, 2e-6 * static_cast<double>(k)))
      << fg::describe(a) << " @ " << fg::describe(b);
}

TEST(MatmulNd, Vectors) {
  SKIP_IF_NO_CUDA();
  const Tensor v = ref::random_cuda({70}, 200), w = ref::random_cuda({70}, 201);
  check_nd(v, w, {});                                        // dot product
  check_nd(v, ref::random_cuda({70, 9}, 202), {9});          // vector @ matrix
  check_nd(ref::random_cuda({5, 70}, 203), w, {5});          // matrix @ vector
  check_nd(ref::random_cuda({2, 3, 4, 70}, 204), w, {2, 3, 4});
  check_nd(v, ref::random_cuda({3, 70, 6}, 205), {3, 6});
}

TEST(MatmulNd, BatchTimesMatrixIsOneMatmul) {
  SKIP_IF_NO_CUDA();
  // Linear on [B, S, C]: all B * S rows in one 2-D matmul.
  check_nd(ref::random_cuda({2, 7, 33}, 210), ref::random_cuda({33, 65}, 211), {2, 7, 65});
  check_nd(ref::random_cuda({2, 3, 4, 5}, 212), ref::random_cuda({5, 6}, 213), {2, 3, 4, 6});
  // Non-contiguous batch: reshaped (copied) into rows first.
  check_nd(ref::random_cuda({7, 2, 33}, 214).transpose(0, 1), ref::random_cuda({33, 8}, 215),
           {2, 7, 8});
}

TEST(MatmulNd, BroadcastBatches) {
  SKIP_IF_NO_CUDA();
  check_nd(ref::random_cuda({4, 5}, 220), ref::random_cuda({3, 5, 6}, 221), {3, 4, 6});
  check_nd(ref::random_cuda({2, 1, 4, 5}, 222), ref::random_cuda({3, 5, 6}, 223), {2, 3, 4, 6});
  check_nd(ref::random_cuda({2, 3, 4, 5}, 224), ref::random_cuda({2, 3, 5, 6}, 225),
           {2, 3, 4, 6});
  check_nd(ref::random_cuda({1, 3, 4, 5}, 226), ref::random_cuda({2, 1, 5, 6}, 227),
           {2, 3, 4, 6});
}

TEST(MatmulNd, AttentionShapes) {
  SKIP_IF_NO_CUDA();
  // Heads split from [B, S, H, D] by transpose: the batch dims can't be merged into one view.
  const Tensor q = ref::random_cuda({2, 6, 3, 8}, 230).transpose(1, 2);  // [2, 3, 6, 8]
  const Tensor k = ref::random_cuda({2, 6, 3, 8}, 231).transpose(1, 2);
  const Tensor scores = fg::matmul(q, k.transpose(2, 3));
  check_nd(q, k.transpose(2, 3), {2, 3, 6, 6});
  check_nd(scores, ref::random_cuda({2, 3, 6, 8}, 232), {2, 3, 6, 8});
}

TEST(MatmulNd, EmptyDims) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_EQ(fg::matmul(fg::empty({0, 4, 5}, gpu), fg::ones({5, 6}, gpu)).shape(),
            (fg::Shape{0, 4, 6}));
  EXPECT_EQ(fg::matmul(fg::ones({4, 5}, gpu), fg::empty({0, 5, 6}, gpu)).shape(),
            (fg::Shape{0, 4, 6}));
  // K == 0 gives zeros.
  const Tensor z = fg::matmul(fg::empty({2, 3, 0}, gpu), fg::empty({0, 4}, gpu));
  EXPECT_EQ(z.shape(), (fg::Shape{2, 3, 4}));
  EXPECT_TRUE(ref::close(z.to_vector(), std::vector<float>(24, 0.0f)));
  EXPECT_EQ(fg::matmul(fg::empty({0}, gpu), fg::empty({0}, gpu)).item(), 0.0f);
}

// ---- bmm -----------------------------------------------------------------------------

void check_bmm(const Tensor& a, const Tensor& b) {
  const std::int64_t batch = a.size(0), m = a.size(1), k = a.size(2), n = b.size(2);
  const std::vector<float> expected =
      ref::bmm(a.to_vector(), b.to_vector(), batch, m, k, n);
  const Tensor out = fg::bmm(a, b);
  EXPECT_EQ(out.shape(), (fg::Shape{batch, m, n}));
  EXPECT_TRUE(out.is_contiguous());
  EXPECT_TRUE(ref::close(out.to_vector(), expected, 1e-5, 2e-6 * static_cast<double>(k)))
      << fg::describe(a) << " @ " << fg::describe(b);
}

TEST(BmmOps, SizesAroundTiles) {
  SKIP_IF_NO_CUDA();
  std::uint64_t seed = 100;
  for (const std::int64_t batch : {1, 3}) {
    for (const std::int64_t m : {1, 7, 65}) {
      for (const std::int64_t k : {1, 3, 8, 9}) {
        for (const std::int64_t n : {1, 5, 64, 65}) {
          check_bmm(ref::random_cuda({batch, m, k}, seed),
                    ref::random_cuda({batch, k, n}, seed + 1));
          seed += 2;
        }
      }
    }
  }
}

TEST(BmmOps, EachMatrixMatchesMatmulExactly) {
  SKIP_IF_NO_CUDA();
  // The same kernel computes both, so every matrix of the batch is bit-identical.
  const Tensor a = ref::random_cuda({5, 70, 33}, 110);
  const Tensor b = ref::random_cuda({5, 33, 66}, 111);
  const Tensor out = fg::bmm(a, b);
  for (std::int64_t i = 0; i < 5; ++i) {
    EXPECT_EQ(out.select(0, i).to_vector(), fg::matmul(a.select(0, i), b.select(0, i)).to_vector())
        << "matrix " << i;
  }
}

TEST(BmmOps, MoreMatricesThanOneLaunchTakes) {
  SKIP_IF_NO_CUDA();
  // gridDim.y is at most 65535, so the batch is split over two launches.
  check_bmm(ref::random_cuda({70000, 2, 3}, 120), ref::random_cuda({70000, 3, 4}, 121));
}

TEST(BmmOps, TransposedAndStridedInputs) {
  SKIP_IF_NO_CUDA();
  // Transposed matrices (the shape of attention's Q @ K^T).
  const Tensor q = ref::random_cuda({4, 20, 16}, 130), k = ref::random_cuda({4, 24, 16}, 131);
  check_bmm(q, k.transpose(1, 2));
  check_bmm(q.transpose(1, 2), q);
  // Batch not the outermost dimension in memory: rows aren't evenly spaced.
  check_bmm(ref::random_cuda({9, 3, 12}, 132).transpose(0, 1),
            ref::random_cuda({3, 12, 7}, 133));
  // Rows evenly spaced but padded (one 2-D copy) and misaligned.
  check_bmm(ref::random_cuda({3, 10, 9}, 134).slice(2, 1), ref::random_cuda({3, 8, 13}, 135));
  // Every other matrix of the batch.
  check_bmm(ref::random_cuda({6, 5, 8}, 136).slice(0, 0, 6, 2),
            ref::random_cuda({6, 8, 4}, 137).slice(0, 1, 6, 2));
}

TEST(BmmOps, ExpandedBatchSharesOneMatrix) {
  SKIP_IF_NO_CUDA();
  const Tensor w = ref::random_cuda({1, 12, 8}, 140);   // used in place
  const Tensor v = ref::random_cuda({1, 12, 5}, 141);   // padded once
  const Tensor x = ref::random_cuda({6, 7, 12}, 142);
  check_bmm(x, w.expand({6, 12, 8}));
  check_bmm(x, v.expand({6, 12, 5}));
  check_bmm(ref::random_cuda({1, 7, 12}, 143).expand({6, 7, 12}), w.expand({6, 12, 8}));
}

TEST(BmmOps, EmptyDims) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_EQ(fg::bmm(fg::empty({0, 2, 3}, gpu), fg::empty({0, 3, 4}, gpu)).shape(),
            (fg::Shape{0, 2, 4}));
  EXPECT_EQ(fg::bmm(fg::empty({2, 0, 3}, gpu), fg::ones({2, 3, 4}, gpu)).shape(),
            (fg::Shape{2, 0, 4}));
  EXPECT_EQ(fg::bmm(fg::ones({2, 5, 3}, gpu), fg::empty({2, 3, 0}, gpu)).shape(),
            (fg::Shape{2, 5, 0}));
  // K == 0 gives zeros.
  const Tensor z = fg::bmm(fg::empty({3, 70, 0}, gpu), fg::empty({3, 0, 66}, gpu));
  EXPECT_TRUE(ref::close(z.to_vector(), std::vector<float>(3 * 70 * 66, 0.0f)));
}

TEST(BmmOps, RejectsInvalidInputs) {
  SKIP_IF_NO_CUDA();
  const fg::TensorOptions gpu{.device = fg::Device::cuda()};
  EXPECT_THROW(fg::bmm(fg::ones({2, 3}, gpu), fg::ones({3, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::bmm(fg::ones({2, 2, 3}, gpu), fg::ones({3, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::bmm(fg::ones({2, 2, 3}, gpu), fg::ones({3, 3, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::bmm(fg::ones({2, 2, 3}, gpu), fg::ones({2, 4, 2}, gpu)), fg::Error);
  EXPECT_THROW(fg::bmm(fg::ones({2, 2, 3}), fg::ones({2, 3, 2})), fg::Error);  // CPU tensors
  EXPECT_THROW(fg::bmm(fg::ones({2, 2, 3}, gpu), fg::ones({2, 3, 2})), fg::Error);
}

}  // namespace
