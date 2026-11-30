#pragma once
#include <cstdint>
#include <random>
#include <utility>
#include <vector>
#include "board.hpp"
#include "move.hpp"

// Construction of the training targets (PF/PD/Z) and per-ply schedules used
// by self-play.
namespace policy_targets {

// Piecewise-linear interpolation over the points (ply, tau): (1,2.0),(10,1.5),
// (20,1.0),(30,0.75),(40,0.5); constant beyond the endpoints.
float tau_schedule_explore(int ply);
// Temperature of the searched move at ply (1-based): tau_schedule_explore,
// or 0 (the most visited move) after temp_zero_after_ply plies when that is
// positive. The schedule alone never goes below 0.5, so moves stayed random
// to the end of the game, winning endgames included.
float explore_temperature(int ply, int temp_zero_after_ply);

// The draw penalty of a cycle.
float get_draw_penalty(int cycle);

// Move choice without a search: tau<=0 and eps==0 -> deterministic argmax;
// otherwise probs = vals^(1/tau) renormalized, then mixed with uniform noise
// (eps-greedy) and sampled.
Move sample_policy_move(const std::vector<std::pair<Move, float>>& pi, float tau, float eps, std::mt19937& rng);

// Builds PF[64]/PD[64,64] from a (move, prob) distribution over the legal
// moves (weighted bincount over from / (from,to)) — THEN normalizes PD PER
// ROW so that every row f with PF[f]>0 sums to 1 (true P(to|from)), as
// train.py's loss assumes (log_softmax(delta_logits, dim=row)).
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

// The PP target (with --underpromotion): pp_out[PROMO_HEAD_SIZE] (see
// move.hpp) gets, for each promotion in pi (a pawn of the side to move in
// st reaching the last rank), the probabilities of its four pieces
// normalized to sum 1 — the piece's share of the (from, to) cell that
// build_pf_pd puts all four in; the rows of promotions not in pi, or with
// no mass, stay 0. No flip: the canonical frame flips ranks only, and a row
// is a file and a direction, the same for both colors.
void build_pp(const std::vector<std::pair<Move, float>>& pi, const BoardState& st, float* pp_out);

// Dynamic label smoothing by branching factor: eps_local = policy_smooth_eps
// * min(1, k/40) where k = number of moves in the distribution — applied IN
// PLACE before build_pf_pd.
void apply_label_smoothing(std::vector<std::pair<Move, float>>* pi, float policy_smooth_eps);

// Z labels: winner=+1/-1/0 (0 = draw), draw_penalty already resolved for the
// current cycle (get_draw_penalty(cycle)). Decisive outcome: +1 to the
// winner, -1 to the loser. Draw: -abs(draw_penalty) for BOTH sides (no sign
// alternation).
std::vector<float> compute_z_labels(int winner, const std::vector<int8_t>& players, float draw_penalty);

}  // namespace policy_targets
