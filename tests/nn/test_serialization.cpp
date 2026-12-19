#include "flashgrad/nn/serialization.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/gpt.h"
#include "flashgrad/nn/linear.h"
#include "flashgrad/nn/module.h"
#include "flashgrad/nn/sequential.h"

// nn::save_parameters and nn::load_parameters. Files go to the test temporary directory.
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;

// A module that just holds the given parameters.
class Params : public nn::Module {
 public:
  explicit Params(const std::vector<std::pair<std::string, Tensor>>& parameters) {
    for (const auto& [name, value] : parameters) register_parameter(name, value);
  }
  Tensor forward(const Tensor& x) override { return x; }
};

// Random parameters of the given shapes, on the CPU.
std::shared_ptr<Params> random_params(const std::vector<std::pair<std::string, fg::Shape>>& specs,
                                      std::uint64_t seed) {
  fg::Generator gen(seed);
  std::vector<std::pair<std::string, Tensor>> parameters;
  for (const auto& [name, shape] : specs) parameters.emplace_back(name, fg::randn(shape, {}, &gen));
  return std::make_shared<Params>(parameters);
}

std::filesystem::path temp_path(const std::string& name) {
  return std::filesystem::path(::testing::TempDir()) / ("flashgrad_" + name + ".ckpt");
}

std::vector<char> read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::filesystem::path& path, const std::vector<char>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void expect_same_parameters(const nn::Module& a, const nn::Module& b) {
  const auto pa = a.named_parameters();
  const auto pb = b.named_parameters();
  ASSERT_EQ(pa.size(), pb.size());
  for (std::size_t i = 0; i < pa.size(); ++i) {
    EXPECT_EQ(pa[i].first, pb[i].first);
    EXPECT_EQ(pa[i].second.shape(), pb[i].second.shape()) << pa[i].first;
    EXPECT_EQ(pa[i].second.to_vector(), pb[i].second.to_vector()) << pa[i].first;
  }
}

const std::vector<std::pair<std::string, fg::Shape>> kSpecs = {
    {"weight", {3, 4}}, {"scalar", {}}, {"empty", {0}}, {"odd", {1, 257}}};

TEST(Serialization, RoundTrip) {
  const auto saved = random_params(kSpecs, 1);
  const auto loaded = random_params(kSpecs, 2);
  const auto path = temp_path("round_trip");
  nn::save_parameters(*saved, path);
  nn::load_parameters(*loaded, path);
  expect_same_parameters(*saved, *loaded);
  EXPECT_FALSE(std::filesystem::exists(path.string() + ".partial"));
}

TEST(Serialization, LoadingKeepsParametersLeavesThatRequireGrad) {
  const auto saved = random_params(kSpecs, 1);
  const auto loaded = random_params(kSpecs, 2);
  const auto path = temp_path("leaves");
  nn::save_parameters(*saved, path);
  nn::load_parameters(*loaded, path);
  for (const Tensor& p : loaded->parameters()) {
    EXPECT_TRUE(p.is_leaf());
    EXPECT_TRUE(p.requires_grad());
  }
}

TEST(Serialization, FileFormat) {
  // Pins the documented layout, which readers outside the library rely on.
  const Params module({{"w", fg::tensor({1.5f, -2.0f}, {2, 1})}});
  const auto path = temp_path("format");
  nn::save_parameters(module, path);
  const std::vector<char> bytes = read_file(path);

  std::vector<char> expected = {'F', 'G', 'P', 'A', 'R', 'A', 'M', 'S'};
  const auto append = [&expected](const auto& value) {
    const char* p = reinterpret_cast<const char*>(&value);
    expected.insert(expected.end(), p, p + sizeof(value));
  };
  append(std::uint32_t{1});  // version
  append(std::uint64_t{1});  // one tensor
  append(std::uint64_t{1});  // name length
  expected.push_back('w');
  append(std::uint64_t{2});  // dimensions
  append(std::int64_t{2});
  append(std::int64_t{1});
  append(1.5f);
  append(-2.0f);
  EXPECT_EQ(bytes, expected);
}

TEST(Serialization, RoundTripOfAGPT) {
  const nn::GPTConfig config{
      .vocab_size = 11, .block_size = 8, .embed_dim = 8, .num_heads = 2, .num_layers = 2};
  fg::manual_seed(1);
  const auto saved = std::make_shared<nn::GPT>(config);
  fg::manual_seed(2);
  const auto loaded = std::make_shared<nn::GPT>(config);
  const auto path = temp_path("gpt");
  nn::save_parameters(*saved, path);
  nn::load_parameters(*loaded, path);
  expect_same_parameters(*saved, *loaded);
}

TEST(Serialization, LoadsIntoCudaParameters) {
  SKIP_IF_NO_CUDA();
  const auto path = temp_path("cuda");
  const nn::Linear cpu_layer(5, 3);
  nn::save_parameters(cpu_layer, path);
  nn::Linear gpu_layer(5, 3, {.device = fg::Device::cuda()});
  nn::load_parameters(gpu_layer, path);
  EXPECT_TRUE(gpu_layer.weight().device().is_cuda());
  expect_same_parameters(cpu_layer, gpu_layer);

  // And back: saving copies CUDA parameters to the host.
  const auto path2 = temp_path("cuda_back");
  nn::save_parameters(gpu_layer, path2);
  EXPECT_EQ(read_file(path), read_file(path2));
}

TEST(Serialization, RejectsAMissingFileOrWrongMagic) {
  auto module = random_params(kSpecs, 1);
  EXPECT_THROW(nn::load_parameters(*module, temp_path("does_not_exist")), fg::Error);
  const auto path = temp_path("magic");
  nn::save_parameters(*module, path);
  std::vector<char> bytes = read_file(path);
  bytes[0] = 'X';
  write_file(path, bytes);
  EXPECT_THROW(nn::load_parameters(*module, path), fg::Error);
}

TEST(Serialization, RejectsTruncatedOrPaddedFiles) {
  const auto saved = random_params(kSpecs, 1);
  const auto path = temp_path("truncated");
  nn::save_parameters(*saved, path);
  const std::vector<char> bytes = read_file(path);
  for (const std::size_t keep : {std::size_t{4}, std::size_t{20}, bytes.size() - 1}) {
    write_file(path, std::vector<char>(bytes.begin(), bytes.begin() + keep));
    const auto loaded = random_params(kSpecs, 2);
    EXPECT_THROW(nn::load_parameters(*loaded, path), fg::Error) << "kept " << keep << " bytes";
  }
  std::vector<char> padded = bytes;
  padded.push_back('\0');
  write_file(path, padded);
  const auto loaded = random_params(kSpecs, 2);
  EXPECT_THROW(nn::load_parameters(*loaded, path), fg::Error);
}

TEST(Serialization, RejectsMismatchedParametersWithoutChangingAny) {
  const auto path = temp_path("mismatch");
  nn::save_parameters(*random_params({{"a", {2}}, {"b", {3}}}, 1), path);

  // Wrong shape for "b": "a" must keep its value too.
  const auto wrong_shape = random_params({{"a", {2}}, {"b", {4}}}, 2);
  const std::vector<float> a_before = wrong_shape->parameters()[0].to_vector();
  EXPECT_THROW(nn::load_parameters(*wrong_shape, path), fg::Error);
  EXPECT_EQ(wrong_shape->parameters()[0].to_vector(), a_before);

  // A parameter the file doesn't have, and a file with a parameter the module doesn't have.
  const auto missing = random_params({{"a", {2}}, {"b", {3}}, {"c", {1}}}, 3);
  EXPECT_THROW(nn::load_parameters(*missing, path), fg::Error);
  const auto extra = random_params({{"a", {2}}}, 4);
  EXPECT_THROW(nn::load_parameters(*extra, path), fg::Error);
}

TEST(Serialization, MatchesParametersByName) {
  const auto path = temp_path("by_name");
  const auto saved = random_params({{"a", {2}}, {"b", {2}}}, 1);
  nn::save_parameters(*saved, path);
  const auto reordered = std::make_shared<Params>(
      std::vector<std::pair<std::string, Tensor>>{{"b", fg::zeros({2})}, {"a", fg::zeros({2})}});
  nn::load_parameters(*reordered, path);
  EXPECT_EQ(reordered->parameters()[0].to_vector(), saved->parameters()[1].to_vector());
  EXPECT_EQ(reordered->parameters()[1].to_vector(), saved->parameters()[0].to_vector());
}

}  // namespace
