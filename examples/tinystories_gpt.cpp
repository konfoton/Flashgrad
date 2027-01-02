// Trains a GPT on TinyStories (Eldan & Li, 2023), short stories in simple English, with data
// parallelism over several GPUs: one replica of the model per GPU, all driven by this one host
// thread, gradients averaged by distributed::DataParallel after every step. The defaults are a
// model of about 23M parameters (6 layers, 8 heads, width 512, context 512, BPE vocabulary of
// 8192) that a few GPUs train on about one pass over the data in a couple of hours.
//
//   tinystories_gpt                         every visible GPU, one rank each
//   tinystories_gpt --ranks=4               4 ranks, spread round-robin over the GPUs (several
//                                           ranks on one GPU simulate a multi-GPU run)
//   tinystories_gpt --prepare-only=1        tokenizer and tokens only, no GPU needed
//   tinystories_gpt --max-iters=0 --init-from=tinystories_out/best.ckpt   evaluate and sample
//   tinystories_gpt --help                  all options
//
// Data: TinyStoriesV2-GPT4-train.txt and -valid.txt from huggingface.co/datasets/roneneldan/
// TinyStories in --data (2.2 GB and 22 MB), stories separated by "<|endoftext|>" lines:
//
//   url=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main
//   mkdir -p datasets/tinystories && cd datasets/tinystories
//   for f in train valid; do curl -LO $url/TinyStoriesV2-GPT4-$f.txt; done
//
// Preparation, cached in --out so later runs skip it: a SentencePiece BPE vocabulary learned
// from the first --tokenizer-sample-mb of training stories (byte fallback, so any text
// round-trips), then every story encoded on all CPU cores into train.u16 / val.u16. Each story
// ends with a "<|endoftext|>" line, which the model learns to write, so sampling stops there.
//
// Training: the training tokens are split into one contiguous shard per rank, and each rank's
// DataLoader draws non-overlapping windows of --block-size tokens from its shard in random
// order (an epoch of all ranks is one pass over the data). A step is --grad-accum micro-batches
// of --micro-batch windows on every rank, then one gradient average, gradient clipping and an
// AdamW step on every rank, so the step covers ranks * grad_accum * micro_batch * block_size
// tokens. Evaluation splits the first --eval-tokens of the validation stories between the ranks
// and reports the mean loss per token and bits per byte (comparable across tokenizers); it also
// checks that the replicas are still identical and writes a sample story to samples.txt.
//
// Output (--out, default tinystories_out/): train.csv and eval.csv (for plots), samples.txt,
// best.ckpt (rank 0's parameters with the lowest validation loss) and last.ckpt. A checkpoint
// holds the parameters only: --init-from restarts from them with a fresh optimizer state.
// Needs a GPU for training; skips when there is none or when the data is missing.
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
#include <string_view>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#include "bpe_tokenizer.h"
#include "flashgrad/flashgrad.h"

namespace fg = flashgrad;
namespace nn = flashgrad::nn;
namespace optim = flashgrad::optim;
namespace dist = flashgrad::distributed;

namespace {

constexpr std::string_view kEndOfText = "<|endoftext|>";

// ---- Options --------------------------------------------------------------------------

struct Options {
  std::filesystem::path data = FLASHGRAD_TINYSTORIES_DIR;
  std::filesystem::path out = "tinystories_out";
  int vocab_size = 8192;
  int tokenizer_sample_mb = 50;
  int prepare_only = 0;
  std::filesystem::path init_from;
  int ranks = 0;  // 0: one per visible GPU
  std::int64_t block_size = 512;
  std::int64_t micro_batch = 32;
  std::int64_t grad_accum = 2;
  std::int64_t layers = 6;
  std::int64_t heads = 8;
  std::int64_t embed_dim = 512;
  std::int64_t max_iters = 4000;
  std::int64_t eval_interval = 250;
  std::int64_t eval_tokens = std::int64_t{2} << 20;
  std::int64_t log_interval = 10;
  float lr = 1e-3f;
  float min_lr = 1e-4f;
  std::int64_t warmup_iters = 200;
  float weight_decay = 0.1f;
  float beta2 = 0.95f;
  float grad_clip = 1.0f;  // 0 turns clipping off
  std::int64_t sample_tokens = 300;
  float temperature = 0.8f;
  int top_k = 50;
  std::uint64_t seed = 1337;
  int workers = 1;  // DataLoader threads per rank
};

void print_usage(const Options& d) {
  std::cout << "usage: tinystories_gpt [--option=value ...]\n"
            << "  --data=DIR               TinyStoriesV2-GPT4-{train,valid}.txt ("
            << d.data.string() << ")\n"
            << "  --out=DIR                outputs and cached tokens (" << d.out.string() << ")\n"
            << "  --vocab-size=N --tokenizer-sample-mb=N   BPE vocabulary, learned from N MB\n"
            << "  --prepare-only=1         stop after the tokenizer and tokens\n"
            << "  --init-from=PATH         start from a checkpoint (e.g. best.ckpt)\n"
            << "  --ranks=N                data-parallel ranks (default: one per GPU)\n"
            << "  --block-size=N --micro-batch=N --grad-accum=N\n"
            << "  --layers=N --heads=N --embed-dim=N\n"
            << "  --max-iters=N --eval-interval=N --eval-tokens=N --log-interval=N\n"
            << "  --lr=X --min-lr=X --warmup-iters=N --weight-decay=X --beta2=X --grad-clip=X\n"
            << "  --sample-tokens=N --temperature=X --top-k=N --seed=N --workers=N\n";
}

// Parses --name=value arguments into `o`; returns false for --help.
bool parse_args(int argc, char** argv, Options& o) {
  using Field = std::variant<std::string*, std::filesystem::path*, int*, std::int64_t*, float*,
                             std::uint64_t*>;
  const std::map<std::string, Field> fields = {
      {"data", &o.data},
      {"out", &o.out},
      {"vocab-size", &o.vocab_size},
      {"tokenizer-sample-mb", &o.tokenizer_sample_mb},
      {"prepare-only", &o.prepare_only},
      {"init-from", &o.init_from},
      {"ranks", &o.ranks},
      {"block-size", &o.block_size},
      {"micro-batch", &o.micro_batch},
      {"grad-accum", &o.grad_accum},
      {"layers", &o.layers},
      {"heads", &o.heads},
      {"embed-dim", &o.embed_dim},
      {"max-iters", &o.max_iters},
      {"eval-interval", &o.eval_interval},
      {"eval-tokens", &o.eval_tokens},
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
             "tinystories_gpt: expected --option=value, got '", arg, "' (see --help)");
    const std::string key = arg.substr(2, eq - 2);
    const std::string value = arg.substr(eq + 1);
    const auto it = fields.find(key);
    FG_CHECK(it != fields.end(), "tinystories_gpt: unknown option --", key, " (see --help)");
    std::visit(
        [&](auto* field) {
          using T = std::remove_pointer_t<decltype(field)>;
          if constexpr (std::is_same_v<T, std::string> ||
                        std::is_same_v<T, std::filesystem::path>) {
            *field = value;
          } else {
            std::istringstream in(value);
            in >> *field;
            FG_CHECK(!in.fail() && in.eof(), "tinystories_gpt: bad value '", value, "' for --",
                     key);
          }
        },
        it->second);
  }
  FG_CHECK(o.max_iters >= 0 && o.eval_interval > 0 && o.log_interval > 0,
           "tinystories_gpt: --max-iters must be >= 0 and the intervals positive");
  FG_CHECK(o.ranks >= 0 && o.micro_batch > 0 && o.grad_accum > 0 && o.block_size > 0,
           "tinystories_gpt: --ranks must be >= 0, the batch sizes and --block-size positive");
  FG_CHECK(o.vocab_size > 0 && o.vocab_size <= 65536,
           "tinystories_gpt: --vocab-size must be in [1, 65536] (tokens are stored as uint16)");
  return true;
}

// ---- Data -----------------------------------------------------------------------------

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  FG_CHECK(in.is_open(), "tinystories_gpt: cannot open ", path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The stories of a TinyStories file: the text between "<|endoftext|>" separators, without the
// whitespace around it, empty ones dropped.
std::vector<std::string_view> split_stories(std::string_view text) {
  const auto is_space = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
  std::vector<std::string_view> stories;
  std::size_t start = 0;
  while (start <= text.size()) {
    std::size_t end = text.find(kEndOfText, start);
    if (end == std::string_view::npos) end = text.size();
    std::string_view story = text.substr(start, end - start);
    while (!story.empty() && is_space(story.front())) story.remove_prefix(1);
    while (!story.empty() && is_space(story.back())) story.remove_suffix(1);
    if (!story.empty()) stories.push_back(story);
    start = end + kEndOfText.size();
  }
  return stories;
}

// A story as the model sees it: the story, then a line with the separator.
std::string document(std::string_view story) {
  std::string doc(story);
  doc += '\n';
  doc += kEndOfText;
  doc += '\n';
  return doc;
}

// Encodes every story (as document()) on all cores, in order.
std::vector<std::uint16_t> encode_stories(const std::vector<std::string_view>& stories,
                                          const examples::BpeTokenizer& tokenizer) {
  const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 64);
  std::vector<std::vector<std::uint16_t>> parts(threads);
  std::vector<std::exception_ptr> errors(threads);
  {
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.emplace_back([&, t] {
        try {
          const std::size_t begin = stories.size() * t / threads;
          const std::size_t end = stories.size() * (t + 1) / threads;
          for (std::size_t s = begin; s < end; ++s) {
            for (const int id : tokenizer.encode(document(stories[s]))) {
              parts[t].push_back(static_cast<std::uint16_t>(id));
            }
          }
        } catch (...) {
          errors[t] = std::current_exception();
        }
      });
    }
    for (std::thread& thread : pool) thread.join();  // the lambdas catch every exception
  }
  for (const std::exception_ptr& error : errors) {
    if (error) std::rethrow_exception(error);
  }
  std::vector<std::uint16_t> ids;
  for (const auto& part : parts) ids.insert(ids.end(), part.begin(), part.end());
  return ids;
}

void write_tokens(const std::filesystem::path& path, const std::vector<std::uint16_t>& ids) {
  const std::filesystem::path partial = path.string() + ".partial";
  {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(ids.data()),
              static_cast<std::streamsize>(ids.size() * sizeof(std::uint16_t)));
    FG_CHECK(out.good(), "tinystories_gpt: cannot write ", partial);
  }
  std::filesystem::rename(partial, path);  // an interrupted run never leaves a partial file
}

std::vector<std::uint16_t> read_tokens(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  FG_CHECK(in.is_open(), "tinystories_gpt: cannot open ", path);
  const auto bytes = static_cast<std::size_t>(std::filesystem::file_size(path));
  std::vector<std::uint16_t> ids(bytes / sizeof(std::uint16_t));
  in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(bytes));
  FG_CHECK(in.good(), "tinystories_gpt: cannot read ", path);
  return ids;
}

// Token ids as a 1-D CPU tensor of floats, the way index tensors store them.
fg::Tensor to_tensor(const std::vector<std::uint16_t>& ids, std::size_t count) {
  const fg::Tensor t = fg::empty({static_cast<std::int64_t>(count)});
  float* data = t.data_ptr();
  for (std::size_t i = 0; i < count; ++i) data[i] = static_cast<float>(ids[i]);
  return t;
}

struct Corpus {
  std::unique_ptr<examples::BpeTokenizer> tokenizer;
  std::vector<std::uint16_t> train;
  std::vector<std::uint16_t> val;
};

// The tokenizer and the encoded splits, from the cache in --out when it's there.
Corpus prepare(const Options& o, const std::filesystem::path& train_path,
               const std::filesystem::path& val_path) {
  const std::filesystem::path model_path = o.out / "tokenizer.model";
  const std::filesystem::path train_cache = o.out / "train.u16";
  const std::filesystem::path val_cache = o.out / "val.u16";
  Corpus corpus;
  const auto start = std::chrono::steady_clock::now();
  const auto seconds = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  if (std::filesystem::exists(model_path) && std::filesystem::exists(train_cache) &&
      std::filesystem::exists(val_cache)) {
    corpus.tokenizer = examples::BpeTokenizer::load(model_path);
    corpus.train = read_tokens(train_cache);
    corpus.val = read_tokens(val_cache);
    std::cout << "tokens from " << o.out << " (delete tokenizer.model to prepare them again)\n";
    return corpus;
  }
  std::cout << "reading " << train_path << " ...\n";
  const std::string train_text = read_text(train_path);
  const std::string val_text = read_text(val_path);
  const std::vector<std::string_view> train_stories = split_stories(train_text);
  const std::vector<std::string_view> val_stories = split_stories(val_text);
  std::cout << train_stories.size() << " training and " << val_stories.size()
            << " validation stories (" << std::fixed << std::setprecision(1) << seconds()
            << " s)\n";
  FG_CHECK(!train_stories.empty() && !val_stories.empty(), "tinystories_gpt: no stories in ",
           train_path, " or ", val_path);

  // The vocabulary is learned from the first stories, up to the sample size.
  std::string sample;
  const auto sample_bytes = static_cast<std::size_t>(o.tokenizer_sample_mb) << 20;
  for (const std::string_view story : train_stories) {
    if (sample.size() >= sample_bytes) break;
    sample += document(story);
  }
  std::cout << "learning a BPE vocabulary of " << o.vocab_size << " from "
            << static_cast<double>(sample.size()) / (1 << 20) << " MB of stories ...\n";
  corpus.tokenizer = examples::BpeTokenizer::train(
      sample, o.vocab_size, model_path, {.byte_fallback = true, .character_coverage = 0.9995});
  std::cout << "encoding with " << std::thread::hardware_concurrency() << " threads (" << seconds()
            << " s) ...\n";
  corpus.train = encode_stories(train_stories, *corpus.tokenizer);
  corpus.val = encode_stories(val_stories, *corpus.tokenizer);
  // Byte fallback makes the encoding lossless; check it on the validation split.
  std::string val_docs;
  for (const std::string_view story : val_stories) val_docs += document(story);
  const std::vector<int> val_ids(corpus.val.begin(), corpus.val.end());
  FG_CHECK(corpus.tokenizer->decode(val_ids) == val_docs,
           "tinystories_gpt: the tokenizer doesn't round-trip the validation stories");
  write_tokens(train_cache, corpus.train);
  write_tokens(val_cache, corpus.val);
  std::cout << "cached the tokens in " << o.out << " (" << seconds() << " s)\n";
  return corpus;
}

// ---- Evaluation -----------------------------------------------------------------------

// Sum of -ln p(target) over a batch of windows x / y ([rows, block], on the model's device),
// as a 0-dim tensor on that device: queued, not read.
fg::Tensor batch_nll(nn::GPT& model, const fg::Tensor& x, const fg::Tensor& y) {
  const std::int64_t n = x.numel();
  const fg::Tensor logits = model(x).reshape({n, model.config().vocab_size});
  return nn::cross_entropy(logits, y.reshape({n})) * static_cast<float>(n);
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

// Continues `prompt` with up to `count` sampled tokens, feeding the model at most block_size
// tokens, and stops after the end-of-text tokens `stop`.
std::vector<int> generate(nn::GPT& model, std::vector<int> context, const std::vector<int>& stop,
                          std::int64_t count, float temperature, int top_k, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  const std::int64_t block = model.config().block_size;
  const fg::Device device = model.config().device;
  for (std::int64_t i = 0; i < count; ++i) {
    const std::int64_t length = std::min<std::int64_t>(block, std::ssize(context));
    std::vector<float> window;
    for (auto it = context.cend() - length; it != context.cend(); ++it) {
      window.push_back(static_cast<float>(*it));
    }
    const fg::Tensor x = fg::tensor(window, {1, length}, device);
    const fg::Tensor last = model(x).select(0, 0).select(0, length - 1);  // [vocab]
    context.push_back(sample_token(last.to_vector(), temperature, top_k, rng));
    if (!stop.empty() && context.size() >= stop.size() &&
        std::equal(stop.begin(), stop.end(), context.end() - std::ssize(stop))) {
      break;
    }
  }
  return context;
}

// ---- Training -------------------------------------------------------------------------

// One rank: a replica of the model on its device, its optimizers and its share of the data.
struct Rank {
  fg::Device device;
  std::shared_ptr<nn::GPT> model;
  std::unique_ptr<optim::Adam> decay;     // weight matrices and embeddings
  std::unique_ptr<optim::Adam> no_decay;  // biases and LayerNorm parameters
  std::unique_ptr<fg::Generator> generator;
  std::unique_ptr<fg::data::DataLoader> loader;
  fg::data::DataLoader::Iterator it;  // past the end until the first batch
  std::int64_t epochs = 0;            // passes over the shard started
  fg::Tensor val_tokens;              // on `device`
  fg::Tensor loss_sum;                // since the last log line, on `device`
  fg::Tensor grad_norm;

  // The next batch of the shard, starting a new pass when the last one is used up.
  fg::data::Batch next_batch() {
    if (it == loader->end()) {
      it = loader->begin();
      ++epochs;
    }
    fg::data::Batch batch = *it;
    ++it;
    return batch;
  }
};

int run(int argc, char** argv) {
  // Flush every line: the progress of a long run should show up in a log file right away.
  std::cout << std::unitbuf;
  Options o;
  if (!parse_args(argc, argv, o)) {
    print_usage(Options{});
    return 0;
  }
  const std::filesystem::path train_path = o.data / "TinyStoriesV2-GPT4-train.txt";
  const std::filesystem::path val_path = o.data / "TinyStoriesV2-GPT4-valid.txt";
  if (!std::filesystem::exists(train_path) || !std::filesystem::exists(val_path)) {
    std::cout << "TinyStories is not in " << o.data << ", skipping (see the top of "
              << "examples/tinystories_gpt.cpp for the download)\n";
    return 0;
  }
  std::filesystem::create_directories(o.out);

  // ---- Data and tokenizer (host only) ----
  Corpus corpus = prepare(o, train_path, val_path);
  const examples::BpeTokenizer& tokenizer = *corpus.tokenizer;
  std::cout << std::fixed << std::setprecision(4) << "vocabulary " << tokenizer.vocab_size() << ": "
            << corpus.train.size() << " training tokens, " << corpus.val.size()
            << " validation tokens\n";
  if (o.prepare_only != 0) return 0;
  if (!fg::cuda::is_available()) {
    std::cout << "no CUDA device available, skipping the training\n";
    return 0;
  }
  fg::manual_seed(o.seed);

  // ---- Ranks ----
  const int gpus = fg::cuda::device_count();
  const int ranks = o.ranks > 0 ? o.ranks : gpus;
  std::vector<fg::Device> devices;
  for (int r = 0; r < ranks; ++r) devices.push_back(fg::Device::cuda(r % gpus));
  dist::Communicator comm(devices);
  std::cout << ranks << " rank(s) on " << std::min(ranks, gpus) << " GPU(s); peer access:";
  for (int r = 0; r < ranks; ++r) std::cout << ' ' << (comm.direct(r) ? "direct" : "staged");
  std::cout << "\n";

  const nn::GPTConfig base{.vocab_size = tokenizer.vocab_size(),
                           .block_size = o.block_size,
                           .embed_dim = o.embed_dim,
                           .num_heads = o.heads,
                           .num_layers = o.layers};
  const fg::Tensor train_tokens = to_tensor(corpus.train, corpus.train.size());
  // Validation: the first eval_tokens + 1 tokens, as full windows split between the ranks.
  const std::size_t val_count =
      std::min(corpus.val.size(), static_cast<std::size_t>(o.eval_tokens + 1));
  const fg::Tensor val_tokens = to_tensor(corpus.val, val_count);
  const std::int64_t val_windows = (static_cast<std::int64_t>(val_count) - 1) / o.block_size;
  FG_CHECK(val_windows > 0, "tinystories_gpt: fewer than ", o.block_size + 1, " validation tokens");
  double val_target_bytes = 0.0;  // the bytes of text the predicted tokens stand for
  for (std::int64_t k = 1; k <= val_windows * o.block_size; ++k) {
    val_target_bytes +=
        static_cast<double>(tokenizer.token_bytes(corpus.val[static_cast<std::size_t>(k)]));
  }
  corpus.train = {};  // the tensor holds them now
  corpus.train.shrink_to_fit();

  const optim::AdamOptions adam{
      .lr = o.lr, .beta1 = 0.9f, .beta2 = o.beta2, .decoupled_weight_decay = true};
  std::vector<Rank> rank_state(static_cast<std::size_t>(ranks));
  std::vector<std::vector<fg::Tensor>> parameters;
  const std::int64_t shard_tokens = train_tokens.numel() / ranks;
  for (int r = 0; r < ranks; ++r) {
    Rank& rank = rank_state[static_cast<std::size_t>(r)];
    rank.device = devices[static_cast<std::size_t>(r)];
    nn::GPTConfig config = base;
    config.device = rank.device;
    rank.model = std::make_shared<nn::GPT>(config);
    std::vector<fg::Tensor> decay, no_decay;
    for (const fg::Tensor& p : rank.model->parameters()) {
      (p.dim() >= 2 ? decay : no_decay).push_back(p);
    }
    rank.no_decay = std::make_unique<optim::Adam>(no_decay, adam);
    optim::AdamOptions with_decay = adam;
    with_decay.weight_decay = o.weight_decay;
    rank.decay = std::make_unique<optim::Adam>(decay, with_decay);
    parameters.push_back(rank.model->parameters());

    // The rank's shard of the training tokens, as non-overlapping windows in random order.
    const fg::Tensor shard = train_tokens.slice(0, r * shard_tokens, (r + 1) * shard_tokens);
    rank.generator = std::make_unique<fg::Generator>(o.seed + 1 + static_cast<std::uint64_t>(r));
    rank.loader = std::make_unique<fg::data::DataLoader>(
        std::make_shared<fg::data::TokenWindowDataset>(shard, o.block_size, o.block_size),
        fg::data::DataLoaderOptions{.batch_size = o.micro_batch,
                                    .shuffle = true,
                                    .drop_last = true,
                                    .num_workers = o.workers,
                                    .device = rank.device,
                                    .generator = rank.generator.get()});
    FG_CHECK(rank.loader->num_batches() > 0, "tinystories_gpt: a shard of ", shard_tokens,
             " tokens is too short for one micro-batch");
    rank.val_tokens = val_tokens.to(rank.device);
    rank.loss_sum = fg::zeros({}, {.device = rank.device});
    rank.grad_norm = fg::zeros({}, {.device = rank.device});
  }
  if (!o.init_from.empty()) nn::load_parameters(*rank_state.front().model, o.init_from);
  dist::DataParallel dp(comm, parameters);
  dp.broadcast_parameters();  // every replica starts from rank 0's parameters

  std::int64_t parameter_count = 0;
  for (const fg::Tensor& p : parameters.front()) parameter_count += p.numel();
  const std::int64_t tokens_per_step = ranks * o.grad_accum * o.micro_batch * o.block_size;
  std::cout << std::setprecision(2) << "model: " << static_cast<double>(parameter_count) / 1e6
            << "M parameters; " << tokens_per_step << " tokens per step (" << dp.num_buckets()
            << " gradient bucket(s)); " << o.max_iters << " steps = "
            << static_cast<double>(o.max_iters * tokens_per_step) /
                   static_cast<double>(train_tokens.numel())
            << " passes over the data\n"
            << std::setprecision(4);
  const optim::WarmupCosine schedule({.max_lr = o.lr,
                                      .min_lr = o.min_lr,
                                      .warmup_steps = o.warmup_iters,
                                      .decay_steps = std::max(o.max_iters, o.warmup_iters + 1)});

  // ---- Logs, evaluation and samples ----
  std::ofstream train_log(o.out / "train.csv");
  std::ofstream eval_log(o.out / "eval.csv");
  std::ofstream samples(o.out / "samples.txt");
  train_log << std::setprecision(8) << "step,tokens,lr,loss,grad_norm,elapsed_s,tokens_per_s\n";
  eval_log << std::setprecision(8) << "step,tokens,val_loss,val_bpb,elapsed_s\n";
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  const std::vector<int> stop_ids = tokenizer.encode(kEndOfText);
  const std::string prompt = "Once upon a time";
  const auto sample_story = [&](std::uint64_t seed) {
    nn::GPT& model = *rank_state.front().model;
    model.eval();
    const fg::NoGradGuard no_grad;
    const std::vector<int> ids = generate(model, tokenizer.encode(prompt), stop_ids,
                                          o.sample_tokens, o.temperature, o.top_k, seed);
    model.train();
    return tokenizer.decode(ids);
  };

  double best_loss = std::numeric_limits<double>::infinity();
  std::int64_t best_step = -1;
  double eval_seconds = 0.0;  // since the last log line, left out of tokens/s
  const auto run_eval = [&](std::int64_t step) {
    const double eval_start = elapsed();
    // Every rank evaluates its share of the windows, rows [begin, end). The batches go to the
    // ranks in turn (batch 0 of every rank, then batch 1, ...), as in training: the host can
    // only queue about a thousand kernels ahead of a GPU, so giving one rank all its batches
    // first would keep the other GPUs idle until that rank is nearly done.
    std::vector<fg::Tensor> totals;
    {
      const fg::NoGradGuard no_grad;
      struct Share {
        fg::Tensor x_rows, y_rows;  // all validation windows, on the rank's device
        std::int64_t begin, end;
      };
      std::vector<Share> shares;
      for (int r = 0; r < ranks; ++r) {
        Rank& rank = rank_state[static_cast<std::size_t>(r)];
        const std::int64_t tokens = val_windows * o.block_size;
        shares.push_back(
            {.x_rows = rank.val_tokens.slice(0, 0, tokens).view({val_windows, o.block_size}),
             .y_rows = rank.val_tokens.slice(0, 1, tokens + 1).view({val_windows, o.block_size}),
             .begin = val_windows * r / ranks,
             .end = val_windows * (r + 1) / ranks});
        rank.model->eval();
        totals.push_back(fg::zeros({}, {.device = rank.device}));
      }
      for (std::int64_t offset = 0;; offset += o.micro_batch) {
        bool any = false;
        for (int r = 0; r < ranks; ++r) {
          const Share& share = shares[static_cast<std::size_t>(r)];
          const std::int64_t row = share.begin + offset;
          if (row >= share.end) continue;
          any = true;
          const std::int64_t stop = std::min(row + o.micro_batch, share.end);
          fg::Tensor& total = totals[static_cast<std::size_t>(r)];
          total =
              total + batch_nll(*rank_state[static_cast<std::size_t>(r)].model,
                                share.x_rows.slice(0, row, stop), share.y_rows.slice(0, row, stop));
        }
        if (!any) break;
      }
      for (Rank& rank : rank_state) rank.model->train();
    }
    double nll = 0.0;
    for (const fg::Tensor& total : totals) nll += total.item();
    const double loss = nll / static_cast<double>(val_windows * o.block_size);
    const double bpb = nll / val_target_bytes / std::numbers::ln2;
    // The replicas must still be identical: compare a checksum of every rank's parameters.
    std::vector<double> checksums;
    {
      const fg::NoGradGuard no_grad;
      for (const std::vector<fg::Tensor>& list : parameters) {
        fg::Tensor sum = fg::zeros({}, {.device = list.front().device()});
        for (const fg::Tensor& p : list) sum = sum + fg::sum(p * p);
        checksums.push_back(sum.item());
      }
    }
    const bool in_sync = std::all_of(checksums.begin(), checksums.end(),
                                     [&](double c) { return c == checksums[0]; });
    const double t = elapsed();
    std::cout << "step " << step << ": val loss " << loss << ", val bpb " << bpb << " (" << t
              << " s)" << (in_sync ? "" : "  WARNING: the replicas differ") << "\n";
    eval_log << step << ',' << step * tokens_per_step << ',' << loss << ',' << bpb << ',' << t
             << std::endl;
    if (loss < best_loss) {
      best_loss = loss;
      best_step = step;
      nn::save_parameters(*rank_state.front().model, o.out / "best.ckpt");
    }
    samples << "=== step " << step << ", val loss " << loss << " ===\n"
            << sample_story(o.seed + static_cast<std::uint64_t>(step)) << "\n"
            << std::flush;
    eval_seconds += elapsed() - eval_start;
  };

  // ---- Training ----
  std::int64_t step = 0;
  std::int64_t micro_steps = 0;  // since the last log line, per rank
  double last_log_time = 0.0;
  const float accum_scale = 1.0f / static_cast<float>(o.grad_accum);
  while (step < o.max_iters) {
    if (step % o.eval_interval == 0) run_eval(step);
    const float lr = schedule.lr(step);
    for (Rank& rank : rank_state) {
      rank.decay->set_lr(lr);
      rank.no_decay->set_lr(lr);
      rank.decay->zero_grad();
      rank.no_decay->zero_grad();
    }
    // Forward and backward of every micro-batch on every rank. Each call only queues kernels,
    // so all GPUs work at once while this thread moves on to the next rank.
    for (std::int64_t micro = 0; micro < o.grad_accum; ++micro) {
      for (Rank& rank : rank_state) {
        const fg::data::Batch batch = rank.next_batch();
        const std::int64_t n = batch.data.numel();
        const fg::Tensor logits = (*rank.model)(batch.data).reshape({n, base.vocab_size});
        const fg::Tensor loss = nn::cross_entropy(logits, batch.target.reshape({n}));
        (loss * accum_scale).backward();
        rank.loss_sum = rank.loss_sum + loss.detach();  // stays on the GPU: no sync per step
      }
      ++micro_steps;
    }
    dp.average_gradients();  // every rank now holds the mean gradient
    for (Rank& rank : rank_state) {
      if (o.grad_clip > 0.0f) {
        rank.grad_norm = nn::clip_grad_norm_(rank.model->parameters(), o.grad_clip);
      }
      rank.decay->step();
      rank.no_decay->step();
    }
    ++step;

    if (step % o.log_interval == 0 || step == o.max_iters) {
      double loss_sum = 0.0;
      for (Rank& rank : rank_state) {
        loss_sum += rank.loss_sum.item();  // syncs
        rank.loss_sum = fg::zeros({}, {.device = rank.device});
      }
      const double mean_loss = loss_sum / static_cast<double>(micro_steps * ranks);
      const double t = elapsed();
      const double train_seconds = t - last_log_time - eval_seconds;
      const double steps_logged = static_cast<double>(micro_steps / o.grad_accum);
      const double tokens_per_s =
          steps_logged * static_cast<double>(tokens_per_step) / train_seconds;
      const double eta_min = static_cast<double>(o.max_iters - step) *
                             static_cast<double>(tokens_per_step) / tokens_per_s / 60.0;
      const double grad_norm = rank_state.front().grad_norm.item();
      std::cout << "step " << step << ": loss " << mean_loss << ", lr " << std::scientific
                << std::setprecision(2) << lr << std::fixed << std::setprecision(0) << ", "
                << tokens_per_s << " tokens/s, ~" << eta_min << " min left" << std::setprecision(4)
                << "\n";
      train_log << step << ',' << step * tokens_per_step << ',' << lr << ',' << mean_loss << ','
                << grad_norm << ',' << t << ',' << tokens_per_s << '\n';
      micro_steps = 0;
      last_log_time = elapsed();
      eval_seconds = 0.0;
    }
  }
  run_eval(step);
  nn::save_parameters(*rank_state.front().model, o.out / "last.ckpt");
  std::cout << "best: val loss " << best_loss << " at step " << best_step << " (" << elapsed()
            << " s, " << rank_state.front().epochs << " pass(es) over rank 0's shard started)\n";

  // ---- Stories from the best parameters ----
  if (best_step >= 0) nn::load_parameters(*rank_state.front().model, o.out / "best.ckpt");
  for (std::uint64_t i = 0; i < 3; ++i) {
    std::cout << "---- story " << i + 1 << " ----\n" << sample_story(o.seed + 100 + i) << "\n";
  }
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
