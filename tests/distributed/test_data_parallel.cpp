#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/device.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/distributed/communicator.h"
#include "flashgrad/distributed/data_parallel.h"
#include "flashgrad/nn/loss.h"
#include "flashgrad/nn/sequential.h"
#include "flashgrad/optim/sgd.h"
#include "reference.h"

// distributed::DataParallel: gradient averaging and parameter broadcast against host
// references, on ranks simulated on one GPU and, with several GPUs, on real ones; data-parallel
// training against one model trained on the whole batch; argument checks.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace dist = flashgrad::distributed;
using fg::Device;
using fg::Shape;
using fg::Tensor;

std::vector<Device> same_gpu(int ranks) { return std::vector<Device>(ranks, Device::cuda(0)); }

// Shapes with a 0-dim parameter, an empty one, and one larger than the small bucket below, so
// the parameters spread over several buckets.
const std::vector<Shape> kShapes = {{4, 5}, {7}, {}, {0}, {3, 3, 2}, {1}, {2, 3}};
constexpr std::int64_t kSmallBucket = 10;

// Parameters of kShapes on every device, requiring grad, with values from `seed`.
std::vector<std::vector<Tensor>> make_parameters(const std::vector<Device>& devices,
                                                 std::uint64_t seed) {
  std::vector<std::vector<Tensor>> parameters(devices.size());
  for (std::size_t r = 0; r < devices.size(); ++r) {
    for (std::size_t i = 0; i < kShapes.size(); ++i) {
      fg::Generator gen(seed * 1000 + r * 100 + i);
      const Tensor p = fg::randn(kShapes[i], {}, &gen).to(devices[r]);
      p.requires_grad_();
      parameters[r].push_back(p);
    }
  }
  return parameters;
}

// Host gradient values for parameter i of rank r.
std::vector<float> grad_values(std::size_t r, std::size_t i, std::uint64_t seed) {
  fg::Generator gen(seed * 7919 + r * 101 + i);
  return fg::randn(kShapes[i], {}, &gen).to_vector();
}

void expect_mean_gradients(const std::vector<Device>& devices, std::int64_t bucket_numel) {
  SCOPED_TRACE(::testing::Message() << devices.size() << " ranks, buckets of " << bucket_numel);
  const auto parameters = make_parameters(devices, 1);
  for (std::size_t r = 0; r < devices.size(); ++r) {
    for (std::size_t i = 0; i < kShapes.size(); ++i) {
      parameters[r][i].set_grad(fg::tensor(grad_values(r, i, 2), kShapes[i], devices[r]));
    }
  }
  fg::distributed::Communicator comm(devices);
  dist::DataParallel dp(comm, parameters, {.bucket_numel = bucket_numel});
  dp.average_gradients();
  for (std::size_t i = 0; i < kShapes.size(); ++i) {
    SCOPED_TRACE(::testing::Message()
                 << "parameter " << i << ", shape " << fg::to_string(kShapes[i]));
    // The mean over ranks, in double.
    std::vector<double> sum(static_cast<std::size_t>(ref::count(kShapes[i])), 0.0);
    for (std::size_t r = 0; r < devices.size(); ++r) {
      const std::vector<float> g = grad_values(r, i, 2);
      for (std::size_t k = 0; k < sum.size(); ++k) sum[k] += g[k];
    }
    std::vector<float> mean(sum.size());
    for (std::size_t k = 0; k < sum.size(); ++k) {
      mean[k] = static_cast<float>(sum[k] / static_cast<double>(devices.size()));
    }
    const std::vector<float> first = parameters[0][i].grad().to_vector();
    EXPECT_TRUE(ref::close(first, mean, 1e-6, 1e-6));
    for (std::size_t r = 1; r < devices.size(); ++r) {
      EXPECT_EQ(parameters[r][i].grad().to_vector(), first) << "rank " << r;  // identical
    }
  }
}

class DataParallelSimulated : public ::testing::TestWithParam<int> {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }
};

TEST_P(DataParallelSimulated, AverageGradientsIsTheMean) {
  expect_mean_gradients(same_gpu(GetParam()), kSmallBucket);
  expect_mean_gradients(same_gpu(GetParam()), dist::DataParallelOptions{}.bucket_numel);
}

TEST_P(DataParallelSimulated, BroadcastCopiesTheRoot) {
  const int ranks = GetParam();
  const std::vector<Device> devices = same_gpu(ranks);
  const auto parameters = make_parameters(devices, 3);
  const int root = ranks - 1;
  std::vector<std::vector<float>> expected;
  for (const Tensor& p : parameters[static_cast<std::size_t>(root)]) {
    expected.push_back(p.to_vector());
  }
  fg::distributed::Communicator comm(devices);
  dist::DataParallel dp(comm, parameters, {.bucket_numel = kSmallBucket});
  dp.broadcast_parameters(root);
  for (std::size_t r = 0; r < devices.size(); ++r) {
    for (std::size_t i = 0; i < kShapes.size(); ++i) {
      EXPECT_EQ(parameters[r][i].to_vector(), expected[i]) << "rank " << r << ", parameter " << i;
      EXPECT_TRUE(parameters[r][i].requires_grad());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(DataParallel, DataParallelSimulated, ::testing::Values(1, 2, 3, 4));

class DataParallelTest : public ::testing::Test {
 protected:
  void SetUp() override { SKIP_IF_NO_CUDA(); }
};

TEST_F(DataParallelTest, MissingGradientsCountAsZero) {
  const std::vector<Device> devices = same_gpu(3);
  const auto parameters = make_parameters(devices, 4);
  // Parameter 0: a gradient on rank 1 only. Parameter 1: on no rank. The rest: on every rank.
  for (std::size_t r = 0; r < devices.size(); ++r) {
    for (std::size_t i = 0; i < kShapes.size(); ++i) {
      if (i == 1 || (i == 0 && r != 1)) continue;
      parameters[r][i].set_grad(fg::tensor(grad_values(r, i, 5), kShapes[i], devices[r]));
    }
  }
  fg::distributed::Communicator comm(devices);
  dist::DataParallel dp(comm, parameters, {.bucket_numel = kSmallBucket});
  dp.average_gradients();
  std::vector<float> expected = grad_values(1, 0, 5);
  for (float& v : expected) v = static_cast<float>(static_cast<double>(v) / 3.0);
  for (std::size_t r = 0; r < devices.size(); ++r) {
    ASSERT_TRUE(parameters[r][0].grad().defined()) << "rank " << r;
    EXPECT_TRUE(ref::close(parameters[r][0].grad().to_vector(), expected, 1e-6, 1e-7))
        << "rank " << r;
    EXPECT_FALSE(parameters[r][1].grad().defined()) << "rank " << r;
  }
}

TEST_F(DataParallelTest, GradientsArentViewsOfTheBuffers) {
  // A gradient created by average_gradients must survive the next call unchanged.
  const std::vector<Device> devices = same_gpu(2);
  const auto parameters = make_parameters(devices, 6);
  parameters[0][0].set_grad(fg::ones(kShapes[0], {.device = devices[0]}));
  fg::distributed::Communicator comm(devices);
  dist::DataParallel dp(comm, parameters);
  dp.average_gradients();  // rank 1 gets a new gradient: 0.5 everywhere
  const Tensor created = parameters[1][0].grad();
  ASSERT_TRUE(created.defined());
  {
    const fg::NoGradGuard no_grad;
    parameters[0][0].grad().fill_(4.0);
    created.fill_(2.0);
  }
  dp.average_gradients();
  const std::vector<float> threes(static_cast<std::size_t>(ref::count(kShapes[0])), 3.0f);
  EXPECT_EQ(created.to_vector(), threes);
  EXPECT_EQ(parameters[0][0].grad().to_vector(), threes);
}

// Data-parallel SGD over `devices`, each rank on its share of every batch, against one model
// trained on the whole batches: the losses are means over the batch, so the mean of the ranks'
// gradients is the gradient of the whole batch, and the parameters must match.
void expect_matches_one_model(const std::vector<Device>& devices) {
  SCOPED_TRACE(::testing::Message() << devices.size() << " ranks");
  namespace nn = flashgrad::nn;
  const auto ranks = static_cast<std::int64_t>(devices.size());
  const std::int64_t per_rank = 8;
  const std::vector<std::int64_t> sizes = {6, 16, 4};
  fg::manual_seed(7);
  std::vector<std::shared_ptr<nn::MLP>> replicas;
  std::vector<std::vector<Tensor>> parameters;
  std::vector<std::unique_ptr<fg::optim::SGD>> optimizers;
  for (const Device& device : devices) {
    replicas.push_back(std::make_shared<nn::MLP>(sizes, nn::MLPOptions{.device = device}));
    parameters.push_back(replicas.back()->parameters());
    optimizers.push_back(
        std::make_unique<fg::optim::SGD>(parameters.back(), fg::optim::SGDOptions{.lr = 0.5f}));
  }
  fg::distributed::Communicator comm(devices);
  dist::DataParallel dp(comm, parameters);
  dp.broadcast_parameters();

  nn::MLP single(sizes, {.device = Device::cuda(0)});
  {
    const fg::NoGradGuard no_grad;
    for (std::size_t i = 0; i < parameters[0].size(); ++i) {
      single.parameters()[i].copy_(parameters[0][i]);
    }
  }
  fg::optim::SGD single_optimizer(single.parameters(), {.lr = 0.5f});

  fg::Generator gen(11);
  for (int step = 0; step < 4; ++step) {
    const Tensor x = fg::randn({ranks * per_rank, sizes.front()}, {}, &gen);
    std::vector<float> labels;
    for (std::int64_t n = 0; n < ranks * per_rank; ++n) labels.push_back(static_cast<float>(n % 4));
    const Tensor y = fg::tensor(labels);

    for (std::size_t r = 0; r < devices.size(); ++r) {
      const auto begin = static_cast<std::int64_t>(r) * per_rank;
      const Tensor xr = x.slice(0, begin, begin + per_rank).to(devices[r]);
      const Tensor yr = y.slice(0, begin, begin + per_rank).to(devices[r]);
      optimizers[r]->zero_grad();
      nn::cross_entropy((*replicas[r])(xr), yr).backward();
    }
    dp.average_gradients();
    for (const auto& optimizer : optimizers) optimizer->step();

    single_optimizer.zero_grad();
    nn::cross_entropy(single(x.to(Device::cuda(0))), y.to(Device::cuda(0))).backward();
    single_optimizer.step();
  }
  const std::vector<Tensor> expected = single.parameters();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const std::vector<float> want = expected[i].to_vector();
    for (std::size_t r = 0; r < devices.size(); ++r) {
      EXPECT_TRUE(ref::close(parameters[r][i].to_vector(), want, 1e-4, 1e-5))
          << "parameter " << i << ", rank " << r;
    }
    // The replicas stay identical: same averaged gradients, same steps.
    for (std::size_t r = 1; r < devices.size(); ++r) {
      EXPECT_EQ(parameters[r][i].to_vector(), parameters[0][i].to_vector())
          << "parameter " << i << ", rank " << r;
    }
  }
}

TEST_F(DataParallelTest, MatchesOneModelOnTheWholeBatch) {
  expect_matches_one_model(same_gpu(2));
  expect_matches_one_model(same_gpu(3));
}

TEST(DataParallelMultiGpu, MatchesOneModelOnTheWholeBatch) {
  if (flashgrad::cuda::device_count() < 2) GTEST_SKIP() << "needs at least 2 CUDA devices";
  std::vector<Device> devices;
  for (int d = 0; d < flashgrad::cuda::device_count(); ++d) devices.push_back(Device::cuda(d));
  expect_matches_one_model(devices);
  expect_mean_gradients(devices, kSmallBucket);
}

TEST_F(DataParallelTest, RejectsBadArguments) {
  const std::vector<Device> devices = same_gpu(2);
  fg::distributed::Communicator comm(devices);
  const auto parameters = make_parameters(devices, 8);
  // One list per rank.
  EXPECT_THROW(dist::DataParallel(comm, {parameters[0]}), fg::Error);
  // Different numbers of parameters.
  auto fewer = parameters;
  fewer[1].pop_back();
  EXPECT_THROW(dist::DataParallel(comm, fewer), fg::Error);
  // Different shapes.
  auto reshaped = parameters;
  reshaped[1][0] = fg::zeros({5, 4}, {.device = devices[1]});
  EXPECT_THROW(dist::DataParallel(comm, reshaped), fg::Error);
  // On the CPU instead of the rank's device.
  auto on_host = parameters;
  on_host[1][0] = on_host[1][0].cpu();
  EXPECT_THROW(dist::DataParallel(comm, on_host), fg::Error);
  // One replica shared by both ranks.
  EXPECT_THROW(dist::DataParallel(comm, {parameters[0], parameters[0]}), fg::Error);
  // Undefined parameter, empty buckets.
  auto undefined = parameters;
  undefined[0][2] = Tensor();
  EXPECT_THROW(dist::DataParallel(comm, undefined), fg::Error);
  EXPECT_THROW(dist::DataParallel(comm, parameters, {.bucket_numel = 0}), fg::Error);
  // Root out of range.
  dist::DataParallel dp(comm, parameters);
  EXPECT_THROW(dp.broadcast_parameters(2), fg::Error);
  EXPECT_THROW(dp.broadcast_parameters(-1), fg::Error);
}

TEST_F(DataParallelTest, BucketsHoldConsecutiveParameters) {
  const std::vector<Device> devices = same_gpu(2);
  fg::distributed::Communicator comm(devices);
  const auto parameters = make_parameters(devices, 9);
  // kShapes holds 20 + 7 + 1 + 0 + 18 + 1 + 6 = 53 floats: one bucket by default. With at most
  // 10 floats per bucket: [20], [7, 1, 0], [18], [1, 6]; a parameter larger than a bucket gets
  // its own, and an empty one joins the open bucket. With 1 float: every non-empty parameter
  // starts a bucket, and the empty one joins the 0-dim parameter's.
  EXPECT_EQ(dist::DataParallel(comm, parameters).num_buckets(), 1u);
  EXPECT_EQ(dist::DataParallel(comm, parameters, {.bucket_numel = kSmallBucket}).num_buckets(), 4u);
  EXPECT_EQ(dist::DataParallel(comm, parameters, {.bucket_numel = 1}).num_buckets(), 6u);
}

}  // namespace
