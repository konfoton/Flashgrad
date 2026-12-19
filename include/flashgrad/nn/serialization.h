#pragma once

#include <filesystem>

#include "flashgrad/nn/module.h"

namespace flashgrad::nn {

// Checkpoints: the parameters of a module (named_parameters()) in a binary file, by name.
//
//   nn::save_parameters(*model, "best.ckpt");
//   ...
//   auto restored = std::make_shared<nn::GPT>(config);   // same architecture
//   nn::load_parameters(*restored, "best.ckpt");
//
// The format is simple so that other programs (e.g. a comparison script in tools/) can read
// it. All numbers are little-endian:
//
//   8 bytes     magic "FGPARAMS"
//   uint32      format version, 1
//   uint64      number of tensors N
//   N times:    uint64 name length L, then L bytes of the name (no terminator)
//               uint64 number of dimensions D, then D int64 sizes
//               numel float32 values in row-major order
//
// Only parameter values are stored: no optimizer state, no gradients.

// Writes every parameter of `module` to `path`, copying CUDA parameters to the host. The file
// is written next to `path` and renamed at the end, so an interrupted save never leaves a
// partial checkpoint under that name. Throws flashgrad::Error if it can't be written.
void save_parameters(const Module& module, const std::filesystem::path& path);

// Reads a file written by save_parameters into the parameters of `module`, matching them by
// name and copying each to its parameter's device. The file must hold exactly the module's
// parameters with the same shapes; otherwise, or if the file is not a valid checkpoint, it
// throws flashgrad::Error before changing any parameter.
void load_parameters(Module& module, const std::filesystem::path& path);

}  // namespace flashgrad::nn
