#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Minimal ZIP archive writer (STORED method, no compression) — an .npz file
// is simply a ZIP archive containing one .npy per array, so this is enough
// to produce files readable by np.load with no external dependencies
// (zlib/miniz) and no Python. Compression (as np.savez_compressed uses in
// the original) is a possible future improvement to reduce disk usage, not
// necessary for correctness.
namespace zipwriter {

struct ZipEntry {
    std::string name;
    std::vector<uint8_t> data;
};

std::vector<uint8_t> build_zip(const std::vector<ZipEntry>& entries);

}  // namespace zipwriter
