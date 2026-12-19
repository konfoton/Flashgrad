// Trains a GPT on Tiny Shakespeare and reports validation bits per character, the measure that
// compares models with different tokenizers. The defaults reproduce nanoGPT's
// shakespeare_char run (6 layers, 6 heads, width 384, context 256, batch 64, AdamW with lr 1e-3,
// 5000 iterations), except that the library's GPT has no dropout yet (nanoGPT uses 0.2) and
// keeps the biases of its Linear and LayerNorm layers (nanoGPT drops them).
//
//   shakespeare_gpt                                  characters (vocabulary of 65)
//   shakespeare_gpt --tokenizer=bpe --vocab-size=1024  SentencePiece BPE trained on the train split
//   shakespeare_gpt --max-iters=0 --init-from=shakespeare_out/best.ckpt   evaluate and sample only
//   shakespeare_gpt --help                           all options
//
// The text is split by characters before tokenizing (the first 90% for training, the last 10%
// for validation, as in nanoGPT), so every tokenizer is evaluated on the same validation text.
// The BPE vocabulary is learned from the training part only. Evaluation covers the whole
// validation split in non-overlapping windows, and
//
//   bits per character = (sum of -ln p(target) over all predicted tokens)
//                        / (characters those tokens stand for) / ln 2
//
// Tiny Shakespeare is ASCII, so characters are bytes; for other text this is bits per byte.
// nanoGPT's char model reaches a validation loss of 1.47 nats/char (about 2.12 bits/char), with
// dropout 0.2.
//
// Output (--out, default shakespeare_out/): train.csv and eval.csv (for plots), best.ckpt (the
// parameters with the lowest validation loss), tokenizer.model (BPE) and sample.txt.
// Needs a GPU; skips when there is none or when the dataset is missing.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "flashgrad/flashgrad.h"
#include "shakespeare_tokenizers.h"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
namespace optim = flashgrad::optim;

namespace {

// ---- Options --------------------------------------------------------------------------

struct Options {
  std::filesystem::path data = FLASHGRAD_SHAKESPEARE_PATH;
  std::filesystem::path out = "shakespeare_out";
  std::string tokenizer = "char";         // char or bpe
  int vocab_size = 1024;                  // bpe only
  std::filesystem::path tokenizer_model;  // bpe: load this model instead of training one
  std::filesystem::path init_from;        // start from these parameters (save_parameters file)
  std::int64_t block_size = 256;
  std::int64_t batch_size = 64;
  std::int64_t layers = 6;
  std::int64_t heads = 6;
  std::int64_t embed_dim = 384;
  std::int64_t max_iters = 5000;
  std::int64_t eval_interval = 250;
  std::int64_t log_interval = 10;
  float lr = 1e-3f;
  float min_lr = 1e-4f;
  std::int64_t warmup_iters = 100;
  float weight_decay = 0.1f;
  float beta2 = 0.99f;
  float grad_clip = 1.0f;  // 0 turns clipping off
  std::int64_t sample_tokens = 500;
  float temperature = 0.8f;
  int top_k = 200;
  std::uint64_t seed = 1337;
  int workers = 2;
};

void print_usage(const Options& d) {
  std::cout << "usage: shakespeare_gpt [--option=value ...]\n"
            << "  --data=PATH            Tiny Shakespeare input.txt (" << d.data.string() << ")\n"
            << "  --out=DIR              outputs (" << d.out.string() << ")\n"
            << "  --tokenizer=char|bpe   (" << d.tokenizer << ")\n"
            << "  --vocab-size=N         BPE vocabulary size (" << d.vocab_size << ")\n"
            << "  --tokenizer-model=PATH BPE: load a tokenizer.model instead of training one\n"
            << "  --init-from=PATH       start from a checkpoint (e.g. best.ckpt)\n"
            << "  --block-size=N --batch-size=N --layers=N --heads=N --embed-dim=N\n"
            << "  --max-iters=N --eval-interval=N --log-interval=N --warmup-iters=N\n"
            << "  --lr=X --min-lr=X --weight-decay=X --beta2=X --grad-clip=X\n"
            << "  --sample-tokens=N --temperature=X --top-k=N --seed=N --workers=N\n";
}

// Parses --name=value arguments into `o`; returns false for --help.
bool parse_args(int argc, char** argv, Options& o) {
  using Field = std::variant<std::string*, std::filesystem::path*, int*, std::int64_t*, float*,
                             std::uint64_t*>;
  const std::map<std::string, Field> fields = {
      {"data", &o.data},
      {"out", &o.out},
      {"tokenizer", &o.tokenizer},
      {"vocab-size", &o.vocab_size},
      {"tokenizer-model", &o.tokenizer_model},
      {"init-from", &o.init_from},
      {"block-size", &o.block_size},
      {"batch-size", &o.batch_size},
      {"layers", &o.layers},
      {"heads", &o.heads},
      {"embed-dim", &o.embed_dim},
      {"max-iters", &o.max_iters},
      {"eval-interval", &o.eval_interval},
      {"log-interval", &o.log_interval},
      {"lr", &o.lr},
      {"min-lr", &o.min_lr},
      {"warmup-iters", &o.warmup_iters},
      {"weight-decay", &o.weight_decay},
      {"beta2", &o.beta2},
      {"grad-clip", &o.grad_clip},
      {"sample-tokens", &o.sample_tokens},
      {"temperature", &o.temperature},
      {"top-k", &o.top_k},
      {"seed", &o.seed},
      {"workers", &o.workers},
  };
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") return false;
    const std::size_t eq = arg.find('=');
    FG_CHECK(arg.starts_with("--") && eq != std::string::npos,
             "shakespeare_gpt: expected --option=value, got '", arg, "' (see --help)");
    const std::string key = arg.substr(2, eq - 2);
    const std::string value = arg.substr(eq + 1);
    const auto it = fields.find(key);
    FG_CHECK(it != fields.end(), "shakespeare_gpt: unknown option --", key, " (see --help)");
    std::visit(
        [&](auto* field) {
          using T = std::remove_pointer_t<decltype(field)>;
          if constexpr (std::is_same_v<T, std::string> ||
                        std::is_same_v<T, std::filesystem::path>) {
            *field = value;
          } else {
            std::istringstream in(value);
            in >> *field;
            FG_CHECK(!in.fail() && in.eof(), "shakespeare_gpt: bad value '", value, "' for --",
                     key);
          }
        },
        it->second);
  }
  FG_CHECK(o.tokenizer == "char" || o.tokenizer == "bpe",
           "shakespeare_gpt: --tokenizer must be char or bpe, got ", o.tokenizer);
  FG_CHECK(o.max_iters >= 0 && o.eval_interval > 0 && o.log_interval > 0,
           "shakespeare_gpt: --max-iters must be >= 0 and the intervals positive");
  return true;
}

// ---- Data -----------------------------------------------------------------------------

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  FG_CHECK(in.is_open(), "shakespeare_gpt: cannot open ", path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Token ids as floats, the way index tensors store them.
std::vector<float> to_floats(std::vector<int>::const_iterator begin,
                             std::vector<int>::const_iterator end) {
  std::vector<float> values;
  values.reserve(static_cast<std::size_t>(end - begin));
  for (auto it = begin; it != end; ++it) values.push_back(static_cast<float>(*it));
  return values;
}

// Token ids as a 1-D CPU tensor.
fg::Tensor to_tensor(const std::vector<int>& ids) {
  return fg::tensor(to_floats(ids.begin(), ids.end()));
}

std::unique_ptr<shakespeare::Tokenizer> make_tokenizer(const Options& o, const std::string& text,
                                                       const std::string& train_text) {
  if (o.tokenizer == "char") {
    // As in nanoGPT: the vocabulary is every character of the whole file.
    return std::make_unique<shakespeare::CharTokenizer>(text);
  }
#ifdef FLASHGRAD_HAS_SENTENCEPIECE
  if (!o.tokenizer_model.empty()) return shakespeare::BpeTokenizer::load(o.tokenizer_model);
  return shakespeare::BpeTokenizer::train(train_text, o.vocab_size, o.out / "tokenizer.model");
#else
  (void)train_text;
  FG_THROW(
      "shakespeare_gpt: built without SentencePiece, so only --tokenizer=char works "
      "(configure with -DFLASHGRAD_SENTENCEPIECE=ON)");
#endif
}

// ---- Evaluation -----------------------------------------------------------------------

struct Evaluation {
  double loss = 0.0;  // mean -ln p(target) per token, in nats
  double bpc = 0.0;   // bits per character
};

// Evaluates `model` on the whole token sequence `tokens` (1-D, on the GPU): every token after
// the first is predicted once, from the tokens before it in its window of block_size.
// target_chars is the number of characters those predicted tokens stand for.
Evaluation evaluate(nn::GPT& model, const fg::Tensor& tokens, double target_chars,
                    std::int64_t batch_size) {
  const std::int64_t block = model.config().block_size;
  const std::int64_t predicted = tokens.numel() - 1;
  const std::int64_t vocab = model.config().vocab_size;
  FG_CHECK(predicted > 0, "evaluate: need at least 2 tokens, got ", tokens.numel());
  model.eval();
  const fg::NoGradGuard no_grad;
  fg::Tensor total = fg::zeros({}, {.device = tokens.device()});
  const auto add_nll = [&](const fg::Tensor& x, const fg::Tensor& y) {
    const std::int64_t n = x.numel();
    const fg::Tensor logits = model(x).reshape({n, vocab});
    total = total + nn::cross_entropy(logits, y.reshape({n})) * static_cast<float>(n);
  };
  // Full windows as rows of [windows, block]; targets are the same rows shifted by one token.
  const std::int64_t windows = predicted / block;
  const fg::Tensor x_all = tokens.slice(0, 0, windows * block).view({windows, block});
  const fg::Tensor y_all = tokens.slice(0, 1, windows * block + 1).view({windows, block});
  for (std::int64_t row = 0; row < windows; row += batch_size) {
    const std::int64_t end = std::min(row + batch_size, windows);
    add_nll(x_all.slice(0, row, end), y_all.slice(0, row, end));
  }
  const std::int64_t tail = predicted - windows * block;
  if (tail > 0) {
    add_nll(tokens.slice(0, windows * block, predicted).view({1, tail}),
            tokens.slice(0, windows * block + 1, predicted + 1).view({1, tail}));
  }
  model.train();
  const double nll = total.item();
  return {nll / static_cast<double>(predicted), nll / target_chars / std::numbers::ln2};
}

// ---- Sampling -------------------------------------------------------------------------

// Picks the next token from `logits` (on the host): softmax(logits / temperature) restricted
// to the top_k largest logits (all of them when top_k <= 0).
int sample_token(std::vector<float> logits, float temperature, int top_k, std::mt19937_64& rng) {
  for (float& l : logits) l /= temperature;
  if (top_k > 0 && static_cast<std::size_t>(top_k) < logits.size()) {
    std::vector<float> sorted = logits;
    std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<>());
    const float threshold = sorted[static_cast<std::size_t>(top_k - 1)];
    for (float& l : logits) {
      if (l < threshold) l = -std::numeric_limits<float>::infinity();
    }
  }
  const float max_logit = *std::max_element(logits.begin(), logits.end());
  std::vector<double> weights(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    weights[i] = std::exp(static_cast<double>(logits[i] - max_logit));
  }
  std::discrete_distribution<int> distribution(weights.begin(), weights.end());
  return distribution(rng);
}

// Extends `context` by `count` sampled tokens, feeding the model at most block_size tokens.
std::vector<int> generate(nn::GPT& model, std::vector<int> context, std::int64_t count,
                          float temperature, int top_k, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  const std::int64_t block = model.config().block_size;
  model.eval();
  const fg::NoGradGuard no_grad;
  for (std::int64_t i = 0; i < count; ++i) {
    const std::int64_t length = std::min<std::int64_t>(block, std::ssize(context));
    const fg::Tensor x = fg::tensor(to_floats(context.cend() - length, context.cend()), {1, length},
                                    fg::Device::cuda());
    const fg::Tensor last = model(x).select(0, 0).select(0, length - 1);  // [vocab]
    context.push_back(sample_token(last.to_vector(), temperature, top_k, rng));
  }
  model.train();
  return context;
}

int run(int argc, char** argv) {
  Options o;
  if (!parse_args(argc, argv, o)) {
    print_usage(Options{});
    return 0;
  }
  if (!std::filesystem::exists(o.data)) {
    std::cout << o.data << " not found, skipping (the build downloads it; see "
              << "cmake/DownloadShakespeare.cmake)\n";
    return 0;
  }
  std::filesystem::create_directories(o.out);
  fg::manual_seed(o.seed);

  // ---- Data and tokenizer ----
  const std::string text = read_text(o.data);
  const std::size_t split = text.size() * 9 / 10;
  const std::string train_text = text.substr(0, split);
  const std::string val_text = text.substr(split);
  const auto tokenizer = make_tokenizer(o, text, train_text);
  const std::vector<int> train_ids = tokenizer->encode(train_text);
  const std::vector<int> val_ids = tokenizer->encode(val_text);
  // The tokenizer must be lossless, or bits per character would compare different texts.
  FG_CHECK(tokenizer->decode(train_ids) == train_text && tokenizer->decode(val_ids) == val_text,
           "shakespeare_gpt: the ", tokenizer->name(), " tokenizer doesn't round-trip the text");
  std::int64_t val_chars = 0;
  for (const int id : val_ids) val_chars += tokenizer->token_bytes(id);
  FG_CHECK(val_chars == std::ssize(val_text), "shakespeare_gpt: tokens stand for ", val_chars,
           " characters but the validation text has ", val_text.size());
  // Every validation token but the first is predicted.
  const double val_target_chars =
      static_cast<double>(val_chars - tokenizer->token_bytes(val_ids.front()));
  std::cout << std::fixed << std::setprecision(4) << "tokenizer " << tokenizer->name()
            << ": vocabulary " << tokenizer->vocab_size() << ", train " << train_ids.size()
            << " tokens, val " << val_ids.size() << " tokens, "
            << static_cast<double>(val_text.size()) / static_cast<double>(val_ids.size())
            << " chars/token\n";
  // Everything up to here runs on the host, so tokenizers can be compared without a GPU.
  if (!fg::cuda::is_available()) {
    std::cout << "no CUDA device available, skipping the training\n";
    return 0;
  }
  const fg::Device gpu = fg::Device::cuda();

  // ---- Model and optimizers ----
  const nn::GPTConfig config{.vocab_size = tokenizer->vocab_size(),
                             .block_size = o.block_size,
                             .embed_dim = o.embed_dim,
                             .num_heads = o.heads,
                             .num_layers = o.layers,
                             .device = gpu};
  const auto model = std::make_shared<nn::GPT>(config);
  if (!o.init_from.empty()) nn::load_parameters(*model, o.init_from);
  // AdamW decays the weight matrices and embeddings, not biases and LayerNorm parameters.
  std::vector<fg::Tensor> decay, no_decay;
  std::int64_t parameter_count = 0;
  for (const fg::Tensor& p : model->parameters()) {
    (p.dim() >= 2 ? decay : no_decay).push_back(p);
    parameter_count += p.numel();
  }
  std::cout << "model: " << static_cast<double>(parameter_count) / 1e6 << "M parameters\n";
  optim::AdamOptions adam{
      .lr = o.lr, .beta1 = 0.9f, .beta2 = o.beta2, .decoupled_weight_decay = true};
  optim::Adam no_decay_optimizer(no_decay, adam);
  adam.weight_decay = o.weight_decay;
  optim::Adam decay_optimizer(decay, adam);
  const optim::WarmupCosine schedule({.max_lr = o.lr,
                                      .min_lr = o.min_lr,
                                      .warmup_steps = o.warmup_iters,
                                      .decay_steps = std::max(o.max_iters, o.warmup_iters + 1)});

  const fg::Tensor val_tokens = to_tensor(val_ids).to(gpu);
  const auto train_set =
      std::make_shared<fg::data::TokenWindowDataset>(to_tensor(train_ids), o.block_size);
  const fg::data::DataLoader loader(train_set, {.batch_size = o.batch_size,
                                                .shuffle = true,
                                                .drop_last = true,
                                                .num_workers = o.workers,
                                                .device = gpu});
  FG_CHECK(loader.num_batches() > 0,
           "shakespeare_gpt: the training text is too short for one batch of ", o.batch_size,
           " windows of ", o.block_size, " tokens");

  // ---- Training ----
  std::ofstream train_log(o.out / "train.csv");
  std::ofstream eval_log(o.out / "eval.csv");
  train_log << std::setprecision(8) << "step,lr,loss,grad_norm,elapsed_s,tokens_per_s\n";
  eval_log << std::setprecision(8) << "step,val_loss,val_bpc,elapsed_s\n";
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  double best_loss = std::numeric_limits<double>::infinity();
  double best_bpc = 0.0;
  std::int64_t best_step = -1;
  double eval_seconds = 0.0;  // since the last log line, left out of tokens/s
  const auto run_eval = [&](std::int64_t step) {
    const double eval_start = elapsed();
    const Evaluation e = evaluate(*model, val_tokens, val_target_chars, o.batch_size);
    const double t = elapsed();
    std::cout << "step " << step << ": val loss " << e.loss << ", val bpc " << e.bpc << " (" << t
              << " s)\n";
    eval_log << step << ',' << e.loss << ',' << e.bpc << ',' << t << std::endl;
    if (e.loss < best_loss) {
      best_loss = e.loss;
      best_bpc = e.bpc;
      best_step = step;
      nn::save_parameters(*model, o.out / "best.ckpt");
    }
    eval_seconds += elapsed() - eval_start;
  };

  model->train();
  std::int64_t step = 0;
  fg::Tensor loss_sum = fg::zeros({}, {.device = gpu});
  fg::Tensor grad_norm = fg::zeros({}, {.device = gpu});
  std::int64_t losses = 0;
  double last_log_time = 0.0;
  while (step < o.max_iters) {
    for (const fg::data::Batch& batch : loader) {
      if (step >= o.max_iters) break;
      if (step % o.eval_interval == 0) run_eval(step);

      const float lr = schedule.lr(step);
      decay_optimizer.set_lr(lr);
      no_decay_optimizer.set_lr(lr);
      const std::int64_t n = batch.data.numel();
      const fg::Tensor logits = (*model)(batch.data).reshape({n, config.vocab_size});
      const fg::Tensor loss = nn::cross_entropy(logits, batch.target.reshape({n}));
      decay_optimizer.zero_grad();
      no_decay_optimizer.zero_grad();
      loss.backward();
      if (o.grad_clip > 0.0f) grad_norm = nn::clip_grad_norm_(model->parameters(), o.grad_clip);
      decay_optimizer.step();
      no_decay_optimizer.step();
      loss_sum = loss_sum + loss.detach();  // stays on the GPU: no sync per step
      ++losses;
      ++step;

      if (step % o.log_interval == 0) {
        const double mean_loss = loss_sum.item() / static_cast<double>(losses);  // syncs
        const double t = elapsed();
        const double tokens_per_s =
            static_cast<double>(losses * n) / (t - last_log_time - eval_seconds);
        std::cout << "step " << step << ": loss " << mean_loss << ", lr " << std::scientific
                  << std::setprecision(2) << lr << std::fixed << std::setprecision(0) << ", "
                  << tokens_per_s << " tokens/s" << std::setprecision(4) << "\n";
        train_log << step << ',' << lr << ',' << mean_loss << ',' << grad_norm.item() << ',' << t
                  << ',' << tokens_per_s << '\n';
        loss_sum = fg::zeros({}, {.device = gpu});
        losses = 0;
        last_log_time = elapsed();
        eval_seconds = 0.0;
      }
    }
  }
  run_eval(step);
  std::cout << "best: val loss " << best_loss << ", val bpc " << best_bpc << " at step "
            << best_step << " (" << elapsed() << " s)\n";

  // ---- Sample from the best parameters ----
  nn::load_parameters(*model, o.out / "best.ckpt");
  const std::vector<int> prompt = tokenizer->encode("\n");
  const std::vector<int> tokens =
      generate(*model, prompt, o.sample_tokens, o.temperature, o.top_k, o.seed);
  const std::string sample = tokenizer->decode(tokens);
  std::ofstream(o.out / "sample.txt") << sample;
  std::cout << "---- sample ----" << sample << "\n----------------\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
