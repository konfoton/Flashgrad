#include "flashgrad/nn/serialization.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "flashgrad/autograd/grad_mode.h"
#include "flashgrad/core/error.h"
#include "flashgrad/core/shape.h"
#include "flashgrad/core/tensor.h"

namespace flashgrad::nn {

namespace {

static_assert(std::endian::native == std::endian::little,
              "the checkpoint format is little-endian; add byte swapping for this host");

constexpr char kMagic[8] = {'F', 'G', 'P', 'A', 'R', 'A', 'M', 'S'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kMaxNameLength = 1 << 16;
constexpr std::uint64_t kMaxDims = 64;

template <typename T>
void write_value(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

// Reads `bytes` bytes into `dst`; throws if the file ends first.
void read_bytes(std::ifstream& in, void* dst, std::uint64_t bytes,
                const std::filesystem::path& path) {
  if (bytes == 0) return;
  in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
  FG_CHECK(in.good() && static_cast<std::uint64_t>(in.gcount()) == bytes, "load_parameters: ", path,
           " is truncated or unreadable");
}

template <typename T>
T read_value(std::ifstream& in, const std::filesystem::path& path) {
  T value{};
  read_bytes(in, &value, sizeof(T), path);
  return value;
}

// Every tensor in the file, by name, as CPU tensors.
std::map<std::string, Tensor> read_checkpoint(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  FG_CHECK(in.is_open(), "load_parameters: cannot open ", path);
  std::error_code error;
  const std::uint64_t file_size = std::filesystem::file_size(path, error);
  FG_CHECK(!error, "load_parameters: cannot read the size of ", path, ": ", error.message());

  char magic[sizeof(kMagic)];
  read_bytes(in, magic, sizeof(magic), path);
  FG_CHECK(std::memcmp(magic, kMagic, sizeof(kMagic)) == 0, "load_parameters: ", path,
           " is not a flashgrad checkpoint (wrong magic bytes)");
  const auto version = read_value<std::uint32_t>(in, path);
  FG_CHECK(version == kVersion, "load_parameters: ", path, " has format version ", version,
           ", expected ", kVersion);

  const auto count = read_value<std::uint64_t>(in, path);
  std::map<std::string, Tensor> tensors;
  for (std::uint64_t i = 0; i < count; ++i) {
    const auto name_length = read_value<std::uint64_t>(in, path);
    FG_CHECK(name_length > 0 && name_length <= kMaxNameLength, "load_parameters: ", path,
             ": tensor ", i, " has an invalid name length ", name_length);
    std::string name(name_length, '\0');
    read_bytes(in, name.data(), name_length, path);

    const auto dims = read_value<std::uint64_t>(in, path);
    FG_CHECK(dims <= kMaxDims, "load_parameters: ", path, ": tensor '", name, "' has ", dims,
             " dimensions");
    Shape shape(dims);
    for (std::int64_t& size : shape) {
      size = read_value<std::int64_t>(in, path);
      FG_CHECK(size >= 0, "load_parameters: ", path, ": tensor '", name, "' has size ", size);
    }
    const std::int64_t n = numel(shape);
    // A corrupted size must not make us allocate more than the file could hold.
    FG_CHECK(static_cast<std::uint64_t>(n) <= file_size / sizeof(float), "load_parameters: ", path,
             ": tensor '", name, "' of shape ", to_string(shape), " is larger than the file");
    std::vector<float> values(static_cast<std::size_t>(n));
    read_bytes(in, values.data(), values.size() * sizeof(float), path);

    const bool inserted = tensors.emplace(name, tensor(values, shape)).second;
    FG_CHECK(inserted, "load_parameters: ", path, " holds tensor '", name, "' twice");
  }
  in.peek();
  FG_CHECK(in.eof(), "load_parameters: ", path, " has unexpected data after the last tensor");
  return tensors;
}

}  // namespace

void save_parameters(const Module& module, const std::filesystem::path& path) {
  const auto parameters = module.named_parameters();
  std::filesystem::path partial = path;
  partial += ".partial";
  {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    FG_CHECK(out.is_open(), "save_parameters: cannot open ", partial, " for writing");
    out.write(kMagic, sizeof(kMagic));
    write_value(out, kVersion);
    write_value(out, static_cast<std::uint64_t>(parameters.size()));
    for (const auto& [name, parameter] : parameters) {
      write_value(out, static_cast<std::uint64_t>(name.size()));
      out.write(name.data(), static_cast<std::streamsize>(name.size()));
      write_value(out, static_cast<std::uint64_t>(parameter.dim()));
      for (const std::int64_t size : parameter.shape()) write_value(out, size);
      const std::vector<float> values = parameter.to_vector();  // row-major, on the host
      if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
      }
    }
    out.close();
    FG_CHECK(!out.fail(), "save_parameters: writing ", partial, " failed");
  }
  std::error_code error;
  std::filesystem::rename(partial, path, error);
  FG_CHECK(!error, "save_parameters: cannot rename ", partial, " to ", path, ": ", error.message());
}

void load_parameters(Module& module, const std::filesystem::path& path) {
  const std::map<std::string, Tensor> saved = read_checkpoint(path);
  const auto parameters = module.named_parameters();

  // Check everything before changing anything.
  for (const auto& [name, parameter] : parameters) {
    const auto it = saved.find(name);
    FG_CHECK(it != saved.end(), "load_parameters: ", path, " has no parameter '", name, "'");
    FG_CHECK(it->second.shape() == parameter.shape(), "load_parameters: parameter '", name,
             "' has shape ", to_string(it->second.shape()), " in ", path, " but ",
             to_string(parameter.shape()), " in the module");
  }
  if (saved.size() != parameters.size()) {
    std::string extra;
    for (const auto& [name, value] : saved) {
      bool found = false;
      for (const auto& [parameter_name, parameter] : parameters) found |= parameter_name == name;
      if (!found) extra += (extra.empty() ? "'" : ", '") + name + "'";
    }
    FG_THROW("load_parameters: ", path, " holds parameters the module doesn't have: ", extra);
  }

  const NoGradGuard no_grad;
  for (const auto& [name, parameter] : parameters) parameter.copy_(saved.at(name));
}

}  // namespace flashgrad::nn
