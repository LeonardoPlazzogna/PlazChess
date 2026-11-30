#pragma once
#include <cstdint>
#include <functional>
#include <vector>
#include <array>
#include "move.hpp"
#include "feature_config.hpp"

// The search's configuration (SearchConfig), the untried moves and the nodes
// of the tree. main.cpp fills SearchConfig from its command-line flags.
struct SearchConfig {
    int   n_simulations = 400;
    float c_puct = 1.5f;
    int   max_depth = 128;

    float pw_c = 0.0f;
    float pw_alpha = 0.5f;

    // Local wave of leaves grouped into one InferenceEngine request within a
    // single choose_move() (run_sims_batched in mcts_search.cpp); set with
    // --leaf-batch-size.
    int   leaf_batch_size = 32;

    float policy_temperature = 1.0f;
    float root_dirichlet_alpha = 0.0f;
    float root_dirichlet_eps = 0.25f;

    bool  early_stop_enabled = false;
    int   early_stop_check_every = 32;
    int   early_stop_min_visits = 128;
    float early_stop_best_ratio = 0.60f;

    float repeat_penalty_at_root = 0.0f;
    // A position that already occurred in the game or along the current
    // line is a draw inside the search (value 0, not evaluated, not stored in
    // the transposition table, which ignores the history). The rule engines
    // use: whoever is ahead stops repeating, whoever is behind seeks the
    // repetition. false: repetitions are valued like any other position.
    bool repetition_draw = false;
    // Empty by default (training and the Stockfish ladder never set it). The
    // UCI engine's hook: choose_move calls it on its own thread after every
    // wave of simulations, with the simulations done so far;
    // returning true ends the search there, as the early stop does ("stop",
    // a time limit). Between waves the position is back at the root and the
    // tree is not being changed, so the hook may read it (analysis lines).
    std::function<bool(int sims_done)> between_waves;

    // For the UCI engine: two ways to finish won endgames, both off by
    // default (training and the ladder never set them).
    //
    // mate_solver: a node whose mate is proven inside the tree (MCTS-Solver,
    // Winands et al. 2008) is marked won or lost for the player who moved
    // into it, with the plies to the mate; selection and the final choice
    // then take the shortest proven mate and avoid proven losses, and the
    // search stops once a mate is proven at the root.
    bool mate_solver = false;
    // moves_left_slope > 0: the network's moves-left head (plies to the end
    // of the game) steers the choice among moves that clearly win or lose,
    // as Lc0 does: when winning, fewer plies left is better; when losing,
    // more. A child's score gets slope x (its plies left - its parent's),
    // capped at +-moves_left_cap, signed against its Q and scaled by
    // a|Q| + b Q^2 (Lc0's defaults: 0.0027, 0.0346, 1.6521, -0.6521).
    float moves_left_slope = 0.0f;
    // Only where the game is decided: |Q| of the child at least this much
    // (0: always, Lc0's default).
    float moves_left_threshold = 0.0f;
    float moves_left_cap = 0.0346f;
    float moves_left_a = 1.6521f;
    float moves_left_b = -0.6521f;
};

struct UntriedMove {
    Move move;
    float prior = 0.0f;
    float repeat_penalty = 0.0f;
};

// Pooled MCTS node. Allocated/freed exclusively via MctsTree — no direct
// new/delete.
struct MCTSNode {
    MCTSNode* parent = nullptr;
    Move move;
    int player = 0;         // +1 White, -1 Black (the node's perspective)
    float prior = 0.0f;
    float repeat_penalty = 0.0f;

    int N = 0;
    float W = 0.0f;
    float Q = 0.0f;

    MCTSNode** children = nullptr;
    int num_children = 0;
    int capacity_children = 0;

    UntriedMove* untried = nullptr;
    int num_untried = 0;
    // ALLOCATED size of untried[] (fixed from the moment of expand, while
    // num_untried decreases as moves get consumed into children) — needed
    // by untried_pool::release() to return the block to the freelist of the
    // correct size.
    int capacity_untried = 0;

    bool expanded = false;
    bool dirichlet_applied = false;
    uint64_t key = 0;

    int virtual_loss = 0;
    float cached_sqrt_n = 1.0f;

    // For the UCI engine (SearchConfig::mate_solver, moves_left_slope).
    // m_net: the network's plies to the end from this position (-1: not
    // evaluated); m_sum / m_n: the average over the evaluations backed up
    // through this node, each plus its distance below it.
    float m_net = -1.0f;
    float m_sum = 0.0f;
    int m_n = 0;
    // proven: +1 the player who moved into this node mates by force, -1 is
    // mated by force, 0 not proven; mate_plies: plies from this position to
    // the mate (0: this position is the mate).
    int8_t proven = 0;
    int16_t mate_plies = 0;
};

// A leaf collected during a batched wave of select_leaf (run_sims_batched in
// mcts_search.cpp). `path` is the root->leaf path (for virtual loss and
// backup), `leaf_key` the leaf's Zobrist key (for the transposition table).
struct LeafRequest {
    std::vector<MCTSNode*> path;
    int path_len = 0;
    uint64_t leaf_key = 0;
};

// Reusable scratch space for run_sims_batched: the `path`s and the `values`
// of each wave. Living inside MctsTree (one instance per thread, created
// once and reused for all games), the capacity persists across calls and,
// at steady state, no heap allocations happen on the hot path. A regular
// member, not thread_local (see untried_pool.cpp).
struct SearchScratch {
    std::vector<LeafRequest> requests;
    std::vector<std::array<float, feature::FEATURE_SIZE>> features_batch;
    std::vector<int8_t> leaf_stm;  // side to move (+1/-1) of each leaf in features_batch
    std::vector<float> values;
};
