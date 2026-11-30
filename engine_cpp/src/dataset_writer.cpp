#include "dataset_writer.hpp"
#include "npy_format.hpp"
#include "zip_writer.hpp"
#include "feature_config.hpp"
#include "move.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace dataset_writer {

void save_npz_atomic(const std::string& path, const GameArrays& arrays) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    int64_t n = arrays.n;
    std::vector<zipwriter::ZipEntry> entries;
    entries.push_back({"X.npy", npy::build_npy_f4(arrays.X.data(), {n, feature::INPUT_PLANES, 8, 8})});
    entries.push_back({"Z.npy", npy::build_npy_f4(arrays.Z.data(), {n})});
    entries.push_back({"PF.npy", npy::build_npy_f4(arrays.PF.data(), {n, 64})});
    entries.push_back({"PD.npy", npy::build_npy_f4(arrays.PD.data(), {n, 64, 64})});
    entries.push_back({"M.npy", npy::build_npy_f4(arrays.M.data(), {n})});  // moves-left
    if (static_cast<int>(arrays.Q.size()) == n)
        entries.push_back({"Q.npy", npy::build_npy_f4(arrays.Q.data(), {n})});  // search value
    if (!arrays.PP.empty() && arrays.PP.size() == static_cast<size_t>(n) * PROMO_HEAD_SIZE)
        entries.push_back({"PP.npy", npy::build_npy_f4(arrays.PP.data(), {n, 8, 3, 4})});  // promoted piece

    auto zip_bytes = zipwriter::build_zip(entries);

    std::string tmp_path = path + ".tmp";
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot open " + tmp_path + " for writing");
        f.write(reinterpret_cast<const char*>(zip_bytes.data()), static_cast<std::streamsize>(zip_bytes.size()));
        if (!f) throw std::runtime_error("write failed on " + tmp_path);
    }
    fs::rename(tmp_path, path);  // atomic on Windows/POSIX for files on the same volume
}

}  // namespace dataset_writer
