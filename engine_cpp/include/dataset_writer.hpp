#pragma once
#include <string>
#include <vector>

// Writes the self-play dataset in .npz format with the same keys read by
// train.py::ChessDataset — X[N,feature::INPUT_PLANES,8,8] (105 planes with
// the current layout), Z[N], PF[N,64], PD[N,64,64] and M[N] (moves-left),
// all float32 (same dtype as the original per-game/per-chunk files; the
// conversion of PD to float16 only happens in the final concatenation of
// the full dataset, on the train.py side, unchanged).
namespace dataset_writer {

struct GameArrays {
    std::vector<float> X;   // [N, INPUT_PLANES, 8, 8]
    std::vector<float> Z;   // [N]
    std::vector<float> PF;  // [N,64]
    std::vector<float> PD;  // [N,64,64]
    std::vector<float> M;   // [N] — moves-left (plies remaining until game end), MLH target
    int n = 0;
};

// Atomic write: writes to path+".tmp" then renames (same scheme as
// _atomic_savez_fast in the Python prototype). Unlike the original
// (np.savez_compressed), there's no compression here (STORED) — the file is
// still identically readable by np.load, just larger on disk; adding
// deflate is a possible future improvement.
void save_npz_atomic(const std::string& path, const GameArrays& arrays);

}  // namespace dataset_writer
