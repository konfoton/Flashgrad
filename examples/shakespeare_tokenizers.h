#pragma once

// Tokenizers for the Tiny Shakespeare example (shakespeare_gpt.cpp): characters, and BPE
// trained with SentencePiece when the build has it (FLASHGRAD_HAS_SENTENCEPIECE). Both map text
// to ids 0 .. vocab_size() - 1 and back without loss. These are host-side text processing,
// not tensor ops, so they live with the example rather than in the library.

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "flashgrad/core/error.h"

#ifdef FLASHGRAD_HAS_SENTENCEPIECE
#include <sentencepiece_processor.h>
#include <sentencepiece_trainer.h>
#endif

namespace shakespeare {

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;

  virtual std::string name() const = 0;
  virtual std::int64_t vocab_size() const = 0;
  virtual std::vector<int> encode(std::string_view text) const = 0;
  virtual std::string decode(const std::vector<int>& ids) const = 0;
  // How many bytes of text token `id` stands for. Summed over targets, this gives the
  // denominator of bits per byte, the measure that is comparable across tokenizers.
  virtual std::int64_t token_bytes(int id) const = 0;
};

// One token per byte of text. The vocabulary is the sorted set of bytes in the text it is
// built from (65 characters for Tiny Shakespeare), as in nanoGPT's shakespeare_char.
class CharTokenizer : public Tokenizer {
 public:
  explicit CharTokenizer(std::string_view text) {
    std::array<bool, 256> seen{};
    for (const char c : text) seen[static_cast<unsigned char>(c)] = true;
    id_of_.fill(-1);
    for (int byte = 0; byte < 256; ++byte) {
      if (!seen[static_cast<std::size_t>(byte)]) continue;
      id_of_[static_cast<std::size_t>(byte)] = static_cast<int>(chars_.size());
      chars_.push_back(static_cast<char>(byte));
    }
  }

  std::string name() const override { return "char"; }
  std::int64_t vocab_size() const override { return static_cast<std::int64_t>(chars_.size()); }

  std::vector<int> encode(std::string_view text) const override {
    std::vector<int> ids;
    ids.reserve(text.size());
    for (const char c : text) {
      const int id = id_of_[static_cast<unsigned char>(c)];
      FG_CHECK(id >= 0, "CharTokenizer: byte ", static_cast<int>(static_cast<unsigned char>(c)),
               " is not in the vocabulary");
      ids.push_back(id);
    }
    return ids;
  }

  std::string decode(const std::vector<int>& ids) const override {
    std::string text;
    text.reserve(ids.size());
    for (const int id : ids) {
      FG_CHECK(id >= 0 && id < vocab_size(), "CharTokenizer: id ", id, " out of range");
      text.push_back(chars_[static_cast<std::size_t>(id)]);
    }
    return text;
  }

  std::int64_t token_bytes(int /*id*/) const override { return 1; }

 private:
  std::vector<char> chars_;  // id -> byte
  std::array<int, 256> id_of_{};
};

// Splits `text` at '\n' into the lines between newlines: "a\nb\n" gives {"a", "b", ""}.
inline std::vector<std::string_view> split_lines(std::string_view text) {
  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos) {
      lines.push_back(text.substr(start));
      return lines;
    }
    lines.push_back(text.substr(start, end - start));
    start = end + 1;
  }
}

#ifdef FLASHGRAD_HAS_SENTENCEPIECE

// Byte-pair encoding trained with SentencePiece. Settings that matter for Shakespeare:
//   - identity normalization, no dummy prefix and no whitespace cleanup, so decoding gives back
//     exactly the original text (spaces become the piece prefix "▁" and back);
//   - SentencePiece trains on lines and never sees '\n', but newlines carry the structure of a
//     play (speaker names, verse lines). Every '\n' is therefore its own token: a control symbol
//     kNewline that this class inserts between the encoded lines. Merges never cross a line;
//   - character_coverage 1.0: every character of the training text gets a token, and no byte
//     fallback, so the vocabulary isn't spent on 256 byte tokens. A character that isn't in the
//     training text encodes to <unk>, which the example's round-trip check reports.
class BpeTokenizer : public Tokenizer {
 public:
  static constexpr const char* kNewline = "<n>";

  // Trains a vocabulary of vocab_size tokens on `text` and writes the model to `model_path`.
  static std::unique_ptr<BpeTokenizer> train(std::string_view text, int vocab_size,
                                             const std::filesystem::path& model_path) {
    std::vector<std::string> sentences;
    for (const std::string_view line : split_lines(text)) {
      if (!line.empty()) sentences.emplace_back(line);
    }
    const std::unordered_map<std::string, std::string> options = {
        {"model_type", "bpe"},
        {"vocab_size", std::to_string(vocab_size)},
        {"character_coverage", "1.0"},
        {"byte_fallback", "false"},
        {"normalization_rule_name", "identity"},
        {"add_dummy_prefix", "false"},
        {"remove_extra_whitespaces", "false"},
        {"control_symbols", kNewline},
        {"unk_id", "0"},
        {"bos_id", "-1"},
        {"eos_id", "-1"},
        {"pad_id", "-1"},
        {"minloglevel", "1"},  // no progress output
    };
    std::string model;
    const auto status = sentencepiece::SentencePieceTrainer::Train(options, sentences, &model);
    FG_CHECK(status.ok(), "BpeTokenizer: training failed: ", status.ToString());
    {
      std::ofstream out(model_path, std::ios::binary | std::ios::trunc);
      out.write(model.data(), static_cast<std::streamsize>(model.size()));
      FG_CHECK(out.good(), "BpeTokenizer: cannot write ", model_path);
    }
    return std::make_unique<BpeTokenizer>(model);
  }

  // Loads a model written by train().
  static std::unique_ptr<BpeTokenizer> load(const std::filesystem::path& model_path) {
    std::ifstream in(model_path, std::ios::binary);
    FG_CHECK(in.is_open(), "BpeTokenizer: cannot open ", model_path);
    const std::string model{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return std::make_unique<BpeTokenizer>(model);
  }

  // From a serialized SentencePiece model.
  explicit BpeTokenizer(const std::string& serialized_model) {
    const auto status = processor_.LoadFromSerializedProto(serialized_model);
    FG_CHECK(status.ok(), "BpeTokenizer: cannot load the model: ", status.ToString());
    newline_id_ = processor_.PieceToId(kNewline);
    FG_CHECK(processor_.IsControl(newline_id_), "BpeTokenizer: the model has no '", kNewline,
             "' control symbol; was it trained by BpeTokenizer::train?");
    bytes_.resize(static_cast<std::size_t>(processor_.GetPieceSize()));
    for (int id = 0; id < processor_.GetPieceSize(); ++id) {
      bytes_[static_cast<std::size_t>(id)] = piece_bytes(id);
    }
  }

  std::string name() const override { return "bpe"; }
  std::int64_t vocab_size() const override { return processor_.GetPieceSize(); }

  std::vector<int> encode(std::string_view text) const override {
    std::vector<int> ids;
    const std::vector<std::string_view> lines = split_lines(text);
    for (std::size_t i = 0; i < lines.size(); ++i) {
      if (i > 0) ids.push_back(newline_id_);
      const std::vector<int> line_ids = processor_.EncodeAsIds(lines[i]);
      ids.insert(ids.end(), line_ids.begin(), line_ids.end());
    }
    return ids;
  }

  std::string decode(const std::vector<int>& ids) const override {
    std::string text;
    auto begin = ids.begin();
    while (true) {
      const auto end = std::find(begin, ids.end(), newline_id_);
      text += processor_.DecodeIds(std::vector<int>(begin, end));
      if (end == ids.end()) return text;
      text += '\n';
      begin = end + 1;
    }
  }

  std::int64_t token_bytes(int id) const override {
    FG_CHECK(id >= 0 && id < vocab_size(), "BpeTokenizer: id ", id, " out of range");
    return bytes_[static_cast<std::size_t>(id)];
  }

  int newline_id() const { return newline_id_; }
  const sentencepiece::SentencePieceProcessor& processor() const { return processor_; }

 private:
  // Bytes of text the piece decodes to: "▁" (3 bytes in UTF-8) stands for one space.
  std::int64_t piece_bytes(int id) const {
    if (id == newline_id_) return 1;
    if (processor_.IsUnknown(id) || processor_.IsControl(id)) return 0;
    if (processor_.IsByte(id)) return 1;
    static constexpr std::string_view kSpace = "\xe2\x96\x81";  // U+2581 "▁"
    std::string_view piece = processor_.IdToPiece(id);
    std::int64_t bytes = 0;
    while (!piece.empty()) {
      if (piece.starts_with(kSpace)) {
        bytes += 1;
        piece.remove_prefix(kSpace.size());
      } else {
        bytes += 1;
        piece.remove_prefix(1);
      }
    }
    return bytes;
  }

  sentencepiece::SentencePieceProcessor processor_;
  int newline_id_ = -1;
  std::vector<std::int64_t> bytes_;  // token_bytes for every id
};

#endif  // FLASHGRAD_HAS_SENTENCEPIECE

}  // namespace shakespeare
