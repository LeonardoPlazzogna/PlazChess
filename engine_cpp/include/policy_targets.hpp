#pragma once
#include <cstdint>
#include <random>
#include <utility>
#include <vector>
#include "move.hpp"

// Construction of the training targets (PF/PD/Z) and per-ply schedules used
// by self-play — port of scattered functions from the Python prototype
// (tau_schedule_explore, get_draw_penalty, compute_z_labels,
// PolicyOnlyAgent's move-selection logic, and PF/PD construction with the
// per-row normalization fix documented on build_pf_pd below).
namespace policy_targets {

// Piecewise-linear interpolation over the points (ply, tau): (1,2.0),(10,1.5),
// (20,1.0),(30,0.75),(40,0.5) — reconstructed from the exact points of
// _TAU_POINTS in the prototype; constant extrapolation beyond the
// endpoints. Not a byte-for-byte copy of the original code (not read), but
// implements exactly the described semantics ("piecewise-linear
// interpolation").
float tau_schedule_explore(int ply);

// Port of the Python prototype's get_draw_penalty.
float get_draw_penalty(int cycle);

// Port of PolicyOnlyAgent.choose_move: tau<=0 and
// eps==0 -> deterministic argmax; otherwise probs = vals^(1/tau)
// renormalized, then mixed with uniform noise (eps-greedy) and sampled.
Move sample_policy_move(const std::vector<std::pair<Move, float>>& pi, float tau, float eps, std::mt19937& rng);

// Builds PF[64]/PD[64,64] from a (move, prob) distribution over the legal
// moves (weighted bincount over from / (from,to), same scheme as
// the prototype) — THEN normalizes PD PER ROW so that every row f
// with PF[f]>0 sums to 1 (true P(to|from)). FIX relative to the bug
// identified in the prototype, where PD stayed a joint distribution (row f
// summed to PF[f], not 1), inconsistent with train.py's loss
// (log_softmax(delta_logits, dim=row) assumes a per-row target normalized to 1).
//
// pf_out/pd_out are pointers to ALREADY allocated buffers of EXACT size
// 64 / 64*64 (not std::vector<float>*: the caller writes directly into a
// slice of a flat buffer pre-reserved for the whole game, instead of
// allocating two fresh std::vectors for every recorded move — see
// selfplay_worker.cpp).
//
// flip: if true (Black to move), each move's from/to indices are converted
// to the CANONICAL frame (canonical::canon_move_index) before binning, so
// that the policy target is in the same frame the network produces/reads
// the policy in (canonicalized features). MUST match the flip used at
// inference (= Black to move). If false, absolute coordinates.
void build_pf_pd(const std::vector<std::pair<Move, float>>& pi, float* pf_out, float* pd_out, bool flip);

// Dynamic label smoothing by branching factor: eps_local = policy_smooth_eps
// * min(1, k/40) where k = number of moves in the distribution — applied IN
// PLACE before build_pf_pd.
void apply_label_smoothing(std::vector<std::pair<Move, float>>* pi, float policy_smooth_eps);

// Port of compute_z_labels: winner=+1/-1/0 (0 =
// draw), draw_penalty already resolved for the current cycle
// (get_draw_penalty(cycle)). Decisive outcome: +1 to the winner, -1 to the
// loser. Draw: -abs(draw_penalty) for BOTH sides (no sign alternation).
std::vector<float> compute_z_labels(int winner, const std::vector<int8_t>& players, float draw_penalty);

}  // namespace policy_targets
