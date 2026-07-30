#pragma once
#include <vector>
#include <utility>
#include <unordered_map>
#include "mcts_tree.hpp"
#include "chess_position.hpp"
#include "evaluator.hpp"

// Port of select_leaf/simulate_once_pushpop/run_sims_batched/best_child/
// allowed_children/backup/virtual_loss/should_early_stop/sample_from_visits/
// check_instant_mate/MCTSAgentC_choose_move/MCTSAgentC_get_root_policy from
// the C prototype. Exactly the same logic, parameterized on IEvaluator instead
// of Python's policy_fn/value_fn.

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
    // target, conceptually identical to PolicyOnlyAgent._last_clean_pi in
    // the prototype: it must be computed here because choose_move calls
    // tree.advance_root() internally, so a get_root_policy() called AFTER
    // choose_move would return the distribution of the NEXT position, not
    // the one the decision was made on.
    std::vector<std::pair<Move, float>> root_policy_clean;
};

float calculate_puct(const MCTSNode* node, const MCTSNode* child, float c_puct);
MCTSNode* best_child(MCTSNode* node, const SearchConfig& cfg);
int allowed_children(const MCTSNode* node, const SearchConfig& cfg);
void backup(MCTSNode* leaf, float v_leaf_from_root, int root_perspective);

// Main entry point, equivalent to MCTSAgentC_choose_move: handles the
// instant-mate check, root preparation/advancement, Dirichlet noise, root
// repetition penalty, running the simulations (batched or single depending
// on the backend), and the final temperature-based sampling.
ChooseMoveResult choose_move(MctsTree& tree, ChessPosition& pos, IEvaluator& evaluator,
                              const SearchConfig& cfg, bool explore,
                              const std::unordered_map<uint64_t, int>* position_counts = nullptr);

// Port of MCTSAgentC_get_root_policy: visit distribution at the root with
// temperature tau (tau<=0.001 -> one-hot on the most visited).
std::vector<std::pair<Move, float>> get_root_policy(const MctsTree& tree, float tau);

}  // namespace mcts
