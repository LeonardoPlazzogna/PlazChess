#pragma once
#include <string>
#include <vector>

// Writes the self-play dataset in .npz format with the same keys read by
// train.py::ChessDataset — X[N,feature::INPUT_PLANES,8,8] (105 planes with
// the current layout), Z[N], PF[N,64], PD[N,64,64] and M[N] (moves-left),
// all float32.
namespace dataset_writer {

struct GameArrays {
    std::vector<float> X;   // [N, INPUT_PLANES, 8, 8]
    std::vector<float> Z;   // [N]
    std::vector<float> PF;  // [N,64]
    std::vector<float> PD;  // [N,64,64]
    std::vector<float> M;   // [N] — moves-left (plies remaining until game end), MLH target
    std::vector<float> Q;   // [N] — the search's value for the side to move (ChooseMoveResult::search_q), -2 if none
    // [N,8,3,4] — the piece of each promotion (policy_targets::build_pp).
    // Only with --underpromotion: empty without it, and then not written.
    std::vector<float> PP;
    int n = 0;
};

// Atomic write: writes to path+".tmp" then renames. No compression (STORED):
// the file reads with np.load like a compressed one, just larger on disk.
void save_npz_atomic(const std::string& path, const GameArrays& arrays);

}  // namespace dataset_writer
