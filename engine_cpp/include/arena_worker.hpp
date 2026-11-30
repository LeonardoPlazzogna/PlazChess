#pragma once
#include <cstdint>
#include <random>
#include "evaluator.hpp"
#include "game_rules.hpp"
#include "mcts_tree.hpp"

// One game between two evaluators/configs (candidate "A" vs baseline "B"),
// used for SPRT/promotion — no training-data collection (unlike
// SelfPlayWorker). Structure similar to SelfPlayWorker but with two
// MctsTree/IEvaluator, one per side.
class ArenaWorker {
public:
    struct ArenaConfig {
        SearchConfig cfg_a;
        SearchConfig cfg_b;
        int max_plies = 200;             // ARENA_MAX_PLIES
        int open_policy_plies = 6;       // OPEN_POLICY_PLIES_ARENA
        int quickdraw_halfmoves = 100;   // ARENA_QUICKDRAW_HALFMOVES
        bool resign_enable = true;
        int resign_after_plies = 24;     // RESIGN_AFTER_PLIES
        float resign_value = -0.90f;     // RESIGN_VALUE
        int resign_consec_ply = 8;       // RESIGN_CONSEC_PLY
        bool resign_on_search = false;   // as SelfPlayWorker::PlayConfig::resign_on_search
        // Each side's tree also follows the opponent's moves, so a search
        // starts from what that side's previous search explored (as explore
        // does with its single tree). false: a fresh tree at every move.
        bool reuse_trees = false;
        bool a_plays_white = true;
        // Adjudication via Syzygy tablebases (endgames <= N pieces): same as
        // in SelfPlayWorker. Set by main.cpp::run_arena only if
        // --syzygy-path was loaded. Also useful for anchor eval (exact
        // endgames + shorter games).
        bool use_syzygy = false;
    };

    struct ArenaOutcome {
        int result = 0;  // +1 A wins, -1 B wins, 0 draw
        game_rules::Termination termination = game_rules::Termination::None;
        int ply_count = 0;
        std::vector<Move> moves;
        long long reused_visits = 0;  // root visits carried over, summed over the game's searches
    };

    ArenaWorker(IEvaluator& eval_a, IEvaluator& eval_b, uint64_t tree_rng_seed);

    ArenaOutcome play_one_game(const ArenaConfig& cfg, uint64_t game_seed);

private:
    IEvaluator& eval_a_;
    IEvaluator& eval_b_;
    MctsTree tree_a_;
    MctsTree tree_b_;
    std::mt19937 rng_;
};
