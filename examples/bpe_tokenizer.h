#pragma once

// Byte-pair encoding for the GPT examples (tinystories_gpt.cpp), trained with SentencePiece.
// Host-side text processing, not a tensor op, so it lives with the examples rather than in the
// library, and only examples built with SentencePiece (FLASHGRAD_SENTENCEPIECE) include it.

#include <sentencepiece_processor.h>
#include <sentencepiece_trainer.h>

#include <algorithm>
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

namespace examples {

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

// Byte-pair encoding trained with SentencePiece, mapping text to ids 0 .. vocab_size() - 1 and
// back. The settings:
//   - identity normalization, no dummy prefix and no whitespace cleanup, so decoding gives back
//     exactly the original text (spaces become the piece prefix "▁" and back);
//   - SentencePiece trains on lines and never sees '\n', but newlines carry the structure of a
//     text (paragraphs, dialogue). Every '\n' is therefore its own token: a control symbol
//     kNewline that this class inserts between the encoded lines. Merges never cross a line;
//   - by default character_coverage 1.0: every character of the training text gets a token, and
//     no byte fallback, so the vocabulary isn't spent on 256 byte tokens; a character that isn't
//     in the training text encodes to <unk>. BpeTrainOptions turns byte fallback on, so that
//     text the training sample doesn't cover still round-trips.
struct BpeTrainOptions {
  // Characters without a token of their own encode as their UTF-8 bytes (256 byte tokens in
  // the vocabulary) instead of <unk>, so any text round-trips.
  bool byte_fallback = false;
  // Share of the training text's characters that get a token of their own; with byte fallback
  // the rarest rest become bytes.
  double character_coverage = 1.0;
};

class BpeTokenizer {
 public:
  static constexpr const char* kNewline = "<n>";

  // Trains a vocabulary of vocab_size tokens on `text` and writes the model to `model_path`.
  static std::unique_ptr<BpeTokenizer> train(std::string_view text, int vocab_size,
                                             const std::filesystem::path& model_path,
                                             const BpeTrainOptions& train_options = {}) {
    std::vector<std::string> sentences;
    for (const std::string_view line : split_lines(text)) {
      if (!line.empty()) sentences.emplace_back(line);
    }
    const std::unordered_map<std::string, std::string> options = {
        {"model_type", "bpe"},
        {"vocab_size", std::to_string(vocab_size)},
        {"character_coverage", std::to_string(train_options.character_coverage)},
        {"byte_fallback", train_options.byte_fallback ? "true" : "false"},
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

  std::int64_t vocab_size() const { return processor_.GetPieceSize(); }

  std::vector<int> encode(std::string_view text) const {
    std::vector<int> ids;
    const std::vector<std::string_view> lines = split_lines(text);
    for (std::size_t i = 0; i < lines.size(); ++i) {
      if (i > 0) ids.push_back(newline_id_);
      const std::vector<int> line_ids = processor_.EncodeAsIds(lines[i]);
      ids.insert(ids.end(), line_ids.begin(), line_ids.end());
    }
    return ids;
  }

  std::string decode(const std::vector<int>& ids) const {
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

  // How many bytes of text token `id` stands for. Summed over targets, this gives the
  // denominator of bits per byte, the measure that is comparable across tokenizers.
  std::int64_t token_bytes(int id) const {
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

}  // namespace examples
