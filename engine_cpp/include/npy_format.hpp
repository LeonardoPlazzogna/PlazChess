#pragma once
#include <cstdint>
#include <vector>

// Writer for the .npy format (https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)
// for C-order float32 arrays — used by dataset_writer to build the .npz
// files (which are simply ZIP archives of .npy files) read by train.py
// unmodified.
namespace npy {

std::vector<uint8_t> build_npy_f4(const float* data, const std::vector<int64_t>& shape);

}  // namespace npy
