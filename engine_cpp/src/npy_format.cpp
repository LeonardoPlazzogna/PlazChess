#include "npy_format.hpp"
#include <string>

namespace npy {

std::vector<uint8_t> build_npy_f4(const float* data, const std::vector<int64_t>& shape) {
    // Python-style shape string: "(180,)" for 1D, "(180, 64)" for 2D, etc.
    // (same representation as str(tuple) in Python, required by
    // numpy.lib.format's parser, which evaluates the header as a Python
    // literal).
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i > 0) shape_str += ", ";
        shape_str += std::to_string(shape[i]);
    }
    if (shape.size() == 1) shape_str += ",";
    shape_str += ")";

    std::string header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_str + ", }";

    // Total header (magic[6] + version[2] + header-length field[2] + header)
    // must be a multiple of 64 bytes and end with '\n' (numpy convention,
    // not strictly necessary for reading but followed for compatibility).
    constexpr size_t kPrefixLen = 6 + 2 + 2;
    size_t total_len = kPrefixLen + header_dict.size() + 1;  // +1 for '\n'
    size_t padded_len = ((total_len + 63) / 64) * 64;
    header_dict.append(padded_len - total_len, ' ');
    header_dict.push_back('\n');

    size_t n_elements = 1;
    for (int64_t d : shape) n_elements *= static_cast<size_t>(d);

    std::vector<uint8_t> out;
    out.reserve(padded_len + n_elements * sizeof(float));

    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + 6);
    out.push_back(1);  // major version
    out.push_back(0);  // minor version

    uint16_t header_len = static_cast<uint16_t>(header_dict.size());
    out.push_back(static_cast<uint8_t>(header_len & 0xFF));
    out.push_back(static_cast<uint8_t>((header_len >> 8) & 0xFF));

    out.insert(out.end(), header_dict.begin(), header_dict.end());

    const uint8_t* data_bytes = reinterpret_cast<const uint8_t*>(data);
    out.insert(out.end(), data_bytes, data_bytes + n_elements * sizeof(float));

    return out;
}

}  // namespace npy
