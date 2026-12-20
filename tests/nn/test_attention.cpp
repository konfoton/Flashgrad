#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "flashgrad/core/error.h"
#include "flashgrad/core/ops.h"
#include "flashgrad/core/random.h"
#include "flashgrad/core/tensor.h"
#include "flashgrad/cuda/runtime.h"
#include "flashgrad/nn/attention.h"
#include "gradcheck.h"
#include "reference.h"

// nn::CausalSelfAttention: construction and the causal mask (on the CPU), forward and
// gradients (GPU).
namespace {

#define SKIP_IF_NO_CUDA() \
  if (!flashgrad::cuda::is_available()) GTEST_SKIP() << "no CUDA device available"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
using fg::Tensor;
using gradcheck::Values;

TEST(CausalSelfAttention, SizesAndSubmodules) {
  const nn::CausalSelfAttention attn(8, 2, 5);
  EXPECT_EQ(attn.embed_dim(), 8);
  EXPECT_EQ(attn.num_heads(), 2);
  EXPECT_EQ(attn.head_dim(), 4);
  EXPECT_EQ(attn.block_size(), 5);
  std::vector<std::string> names;
  for (const auto& [name, tensor] : attn.named_parameters()) names.push_back(name);
  EXPECT_EQ(names, (std::vector<std::string>{"qkv.weight", "qkv.bias", "proj.weight",
                                             "proj.bias"}));
}

TEST(CausalSelfAttention, RejectsBadSizes) {
  EXPECT_THROW(nn::CausalSelfAttention(0, 1, 4), fg::Error);
  EXPECT_THROW(nn::CausalSelfAttention(8, 0, 4), fg::Error);
  EXPECT_THROW(nn::CausalSelfAttention(8, 2, 0), fg::Error);
  EXPECT_THROW(nn::CausalSelfAttention(8, 3, 4), fg::Error);  // 8 % 3 != 0
}

TEST(CausalSelfAttention, MaskIsZeroOnAndBelowTheDiagonalAndMinusInfinityAbove) {
  for (const std::int64_t n : {1, 2, 5}) {
    const nn::CausalSelfAttention attn(4, 1, n);
    const fg::Tensor& mask = attn.mask();
    ASSERT_TRUE(mask.defined());
    EXPECT_EQ(mask.shape(), fg::Shape({n, n}));
    EXPECT_FALSE(mask.requires_grad());
    const std::vector<float> m = mask.to_vector();
    for (std::int64_t i = 0; i < n; ++i) {
      for (std::int64_t j = 0; j < n; ++j) {
        const float v = m[static_cast<std::size_t>(i * n + j)];
        if (j <= i) {
          EXPECT_EQ(v, 0.0f) << "(" << i << ", " << j << ") of " << n;
        } else {
          EXPECT_TRUE(std::isinf(v) && v < 0.0f) << "(" << i << ", " << j << ") of " << n;
        }
      }
    }
  }
}

// ---- Forward --------------------------------------------------------------------------

// The module's parameters on the host: qkv.weight [C, 3C], qkv.bias [3C], proj.weight [C, C],
// proj.bias [C].
struct HostParams {
  Values w_qkv, b_qkv, w_proj, b_proj;
};

HostParams host_params(const nn::CausalSelfAttention& attn) {
  const auto params = attn.named_parameters();
  return {gradcheck::to_values(params[0].second), gradcheck::to_values(params[1].second),
          gradcheck::to_values(params[2].second), gradcheck::to_values(params[3].second)};
}

// Causal multi-head self-attention of x [B, T, C] on the host, written as plain loops.
Values attention_ref(const Values& x, std::int64_t b_size, std::int64_t t_size,
                     std::int64_t c, std::int64_t heads, const HostParams& p) {
  const std::int64_t d = c / heads;
  const auto at = [](std::int64_t i) { return static_cast<std::size_t>(i); };
  // qkv [B, T, 3C] = x @ w_qkv + b_qkv.
  Values qkv(at(b_size * t_size * 3 * c));
  for (std::int64_t row = 0; row < b_size * t_size; ++row) {
    for (std::int64_t o = 0; o < 3 * c; ++o) {
      double total = p.b_qkv[at(o)];
      for (std::int64_t i = 0; i < c; ++i) {
        total += x[at(row * c + i)] * p.w_qkv[at(i * 3 * c + o)];
      }
      qkv[at(row * 3 * c + o)] = total;
    }
  }
  const auto q = [&](std::int64_t b, std::int64_t t, std::int64_t f) {
    return qkv[at((b * t_size + t) * 3 * c + f)];
  };
  // merged [B, T, C]: the heads' outputs side by side.
  Values merged(at(b_size * t_size * c), 0.0);
  for (std::int64_t b = 0; b < b_size; ++b) {
    for (std::int64_t h = 0; h < heads; ++h) {
      for (std::int64_t i = 0; i < t_size; ++i) {
        // Scores of query i against keys j <= i, then a softmax over them.
        Values scores(at(i + 1));
        double max_score = -1e300;
        for (std::int64_t j = 0; j <= i; ++j) {
          double s = 0.0;
          for (std::int64_t k = 0; k < d; ++k) s += q(b, i, h * d + k) * q(b, j, c + h * d + k);
          scores[at(j)] = s / std::sqrt(static_cast<double>(d));
          max_score = std::max(max_score, scores[at(j)]);
        }
        double denom = 0.0;
        for (double& s : scores) denom += (s = std::exp(s - max_score));
        for (std::int64_t k = 0; k < d; ++k) {
          double total = 0.0;
          for (std::int64_t j = 0; j <= i; ++j) {
            total += scores[at(j)] / denom * q(b, j, 2 * c + h * d + k);
          }
          merged[at((b * t_size + i) * c + h * d + k)] = total;
        }
      }
    }
  }
  // y [B, T, C] = merged @ w_proj + b_proj.
  Values y(at(b_size * t_size * c));
  for (std::int64_t row = 0; row < b_size * t_size; ++row) {
    for (std::int64_t o = 0; o < c; ++o) {
      double total = p.b_proj[at(o)];
      for (std::int64_t i = 0; i < c; ++i) {
        total += merged[at(row * c + i)] * p.w_proj[at(i * c + o)];
      }
      y[at(row * c + o)] = total;
    }
  }
  return y;
}

std::vector<float> to_floats(const Values& v) { return std::vector<float>(v.begin(), v.end()); }

// Every GPU test runs with the FlashAttention kernels (head_dim 32) and with matmul + mask +
// softmax.
class CausalSelfAttentionPaths : public ::testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(Paths, CausalSelfAttentionPaths, ::testing::Bool(),
                         [](const auto& param) { return param.param ? "flash" : "composed"; });

TEST_P(CausalSelfAttentionPaths, ForwardMatchesReference) {
  SKIP_IF_NO_CUDA();
  fg::manual_seed(1);
  nn::CausalSelfAttention attn(64, 2, 7, {.device = fg::Device::cuda(), .flash = GetParam()});
  const HostParams p = host_params(attn);
  // T below block_size, T == block_size and T == 1.
  for (const std::int64_t t : {5, 7, 1}) {
    const Tensor x = ref::random_cuda({2, t, 64}, 2);
    const Tensor y = attn(x);
    EXPECT_EQ(y.shape(), fg::Shape({2, t, 64}));
    const Values expected = attention_ref(gradcheck::to_values(x), 2, t, 64, 2, p);
    EXPECT_TRUE(ref::close(y.to_vector(), to_floats(expected), 1e-4, 1e-5)) << "T " << t;
  }
}

TEST_P(CausalSelfAttentionPaths, ForwardRejectsWrongInputShapes) {
  SKIP_IF_NO_CUDA();
  nn::CausalSelfAttention attn(64, 2, 4, {.device = fg::Device::cuda(), .flash = GetParam()});
  EXPECT_THROW(attn(ref::random_cuda({2, 3, 6}, 3)), fg::Error);  // wrong embed_dim
  EXPECT_THROW(attn(ref::random_cuda({3, 64}, 4)), fg::Error);     // 2-D
  EXPECT_THROW(attn(ref::random_cuda({2, 5, 64}, 5)), fg::Error);  // T > block_size
}

TEST_P(CausalSelfAttentionPaths, ChangingATokenDoesNotChangeEarlierOutputs) {
  SKIP_IF_NO_CUDA();
  constexpr std::int64_t kT = 6, kC = 64, kChanged = 3;
  const fg::Device gpu = fg::Device::cuda();
  nn::CausalSelfAttention attn(kC, 2, kT, {.device = gpu, .flash = GetParam()});
  const Tensor x = ref::random_cuda({1, kT, kC}, 6);
  std::vector<float> changed = x.to_vector();
  for (std::int64_t f = 0; f < kC; ++f) {
    changed[static_cast<std::size_t>(kChanged * kC + f)] += 1.0f;
  }

  const std::vector<float> y = attn(x).to_vector();
  const std::vector<float> y_changed = attn(fg::tensor(changed, {1, kT, kC}, gpu)).to_vector();
  const auto row = [&](const std::vector<float>& v, std::int64_t t) {
    return std::vector<float>(v.begin() + t * kC, v.begin() + (t + 1) * kC);
  };
  for (std::int64_t t = 0; t < kChanged; ++t) {
    EXPECT_TRUE(ref::close(row(y_changed, t), row(y, t), 1e-6, 1e-6)) << "position " << t;
  }
  for (std::int64_t t = kChanged; t < kT; ++t) {
    EXPECT_FALSE(ref::close(row(y_changed, t), row(y, t), 1e-3, 1e-3)) << "position " << t;
  }
}

// ---- Gradients ------------------------------------------------------------------------

TEST_P(CausalSelfAttentionPaths, InputGradientMatchesFiniteDifferences) {
  SKIP_IF_NO_CUDA();
  fg::manual_seed(2);
  nn::CausalSelfAttention attn(64, 2, 6, {.device = fg::Device::cuda(), .flash = GetParam()});
  const HostParams p = host_params(attn);
  const auto op = [&](const std::vector<Tensor>& in) { return attn(in[0]); };
  const auto reference = [&](const std::vector<Values>& in) {
    return attention_ref(in[0], 2, 5, 64, 2, p);
  };
  gradcheck::Options options;
  options.rtol = 1e-3;
  options.atol = 1e-4;
  EXPECT_TRUE(gradcheck::check(op, reference, {ref::random_cuda({2, 5, 64}, 7)}, options));
}

TEST_P(CausalSelfAttentionPaths, EveryParameterGetsAGradient) {
  SKIP_IF_NO_CUDA();
  nn::CausalSelfAttention attn(64, 2, 6, {.device = fg::Device::cuda(), .flash = GetParam()});
  fg::sum(attn(ref::random_cuda({2, 5, 64}, 8))).backward();
  for (const auto& [name, param] : attn.named_parameters()) {
    ASSERT_TRUE(param.grad().defined()) << name;
    EXPECT_EQ(param.grad().shape(), param.shape()) << name;
  }
}

}  // namespace
