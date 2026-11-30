#pragma once
#include <vector>
#include <utility>
#include <unordered_map>
#include "mcts_tree.hpp"
#include "chess_position.hpp"
#include "evaluator.hpp"

// The search: select_leaf/simulate_once_pushpop/run_sims_batched/best_child/
// allowed_children/backup/virtual_loss/should_early_stop/sample_from_visits/
// check_instant_mate/choose_move/get_root_policy, parameterized on
// IEvaluator.

namespace mcts {

struct SearchStats {
    float search_entropy = 0.0f;
    int nodes_visited = 0;
};

struct ChooseMoveResult {
    Move move;
    SearchStats stats;
    bool instant_mate = false;

    // "Clean" visit distribution at the root (tau=1.0, BEFORE choose_move
    // advances the root to the chosen move) — this is the pi training
    // target: it must be computed here because choose_move calls
    // tree.advance_root() internally, so a get_root_policy() called AFTER
    // choose_move would return the distribution of the NEXT position, not
    // the one the decision was made on.
    std::vector<std::pair<Move, float>> root_policy_clean;

    // The search's value for the side to move at the root, the one AlphaGo
    // Zero resigns on: the larger of the root value and the most visited
    // child's value, both from that side's point of view. +1 after an
    // instant mate, 0 when nothing was searched.
    float root_value = 0.0f;

    // The search's value of the position for the side to move, recorded as a
    // value target beside the game result: the Q of the most visited root
    // child (+1 after an instant mate); -2 (outside [-1, 1], not NaN: the
    // engine is built with -ffast-math) when nothing was searched.
    float search_q = -2.0f;
    // Visits the root already had when this search started, carried over
    // from earlier searches by tree reuse (0 for a fresh root).
    int reused_visits = 0;
};

float calculate_puct(const MCTSNode* node, const MCTSNode* child, float c_puct);
MCTSNode* best_child(MCTSNode* node, const SearchConfig& cfg);
// How many times best_child() found no child with a finite score in this
// process (all threads); it then returns the most visited child.
long long unscored_node_count();
// How many times best_child() found SOME children without a finite score
// (it chose among the others); diagnostic, see describe_node.
long long partly_unscored_node_count();
int allowed_children(const MCTSNode* node, const SearchConfig& cfg);
void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective);
// The same, with the plies to the end from the leaf (-1: unknown), for the
// moves-left option of the UCI engine.
void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective, float m_leaf);

// Main entry point: handles the instant-mate check, root
// preparation/advancement, Dirichlet noise, root repetition penalty, running
// the simulations (batched or single depending on the backend), and the
// final temperature-based sampling.
ChooseMoveResult choose_move(MctsTree& tree, ChessPosition& pos, IEvaluator& evaluator,
                              const SearchConfig& cfg, bool explore,
                              const std::unordered_map<uint64_t, int>* position_counts = nullptr);

// Visit distribution at the root with temperature tau (tau<=0.001 ->
// one-hot on the most visited).
std::vector<std::pair<Move, float>> get_root_policy(const MctsTree& tree, float tau);

}  // namespace mcts
