// Regression test for the "stale MCTS tree reused across games" bug (found
// and fixed during code review): SelfPlayWorker/ArenaWorker own a persistent
// MctsTree for their whole lifetime, reused across multiple games.
// mcts_search.cpp::choose_move discarded the previous tree ONLY if
// root_->player differed from the new game's player — an insufficient check
// because with an even max_plies (the common case: 40/60/200), any game that
// reaches the ply limit leaves root_->player identical to that of the next
// game (always +1), so the stale tree got reused on the fresh position,
// silently corrupting the search.
//
// Validation: replays every move of every game on an INDEPENDENT, fresh
// ChessPosition, checking that it's always legal at the moment it was
// chosen. Before the fix, this test failed almost always on the first move
// of the game following one that had reached max_plies.

#include "selfplay_worker.hpp"
#include "evaluator_material.hpp"
#include "engine_init.hpp"
#include <cstdio>

static bool move_is_legal(const ChessPosition& pos, const Move& m) {
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++)
        if (index_to_move(legal.moves[i]) == m) return true;
    return false;
}

int main() {
    init_engine_tables();

    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/777);

    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 32;
    cfg.mcts_cfg.c_puct = 1.5f;
    cfg.mcts_cfg.max_depth = 8;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.mcts_cfg.root_dirichlet_alpha = 0.3f;
    cfg.mcts_cfg.root_dirichlet_eps = 0.25f;
    cfg.mcts_cfg.early_stop_enabled = false;
    cfg.use_mcts = true;
    cfg.max_plies = 10;           // EVEN, deliberately small to maximize the
                                   // number of games that reach the limit
                                   // (the case that triggers the bug).
    cfg.open_policy_plies = 0;
    cfg.use_opening_book = false; // no book, so MCTS always picks the move
    cfg.quickdraw_halfmoves = 200;
    cfg.resign_enable = false;
    cfg.draw_penalty = 0.12f;
    cfg.max_samples_per_game = 100;

    constexpr int N_GAMES = 12;
    int games_hit_ply_limit = 0;
    int total_illegal_moves = 0;

    for (int g = 0; g < N_GAMES; g++) {
        auto outcome = worker.play_one_game(cfg, /*game_seed=*/1000 + g);
        if (outcome.ply_count == cfg.max_plies) games_hit_ply_limit++;

        // Replays every move on an INDEPENDENT, fresh position.
        ChessPosition replay;
        replay.reset();
        int illegal_in_this_game = 0;
        for (size_t i = 0; i < outcome.moves.size(); i++) {
            const Move& mv = outcome.moves[i];
            if (!move_is_legal(replay, mv)) {
                illegal_in_this_game++;
                std::printf("  game %d, ply %zu: ILLEGAL MOVE (%d,%d,%d,%d) replayed on the fresh position\n",
                            g, i, mv.fr, mv.fc, mv.tr, mv.tc);
                break;  // the position has now diverged, no point continuing
            }
            replay.push(mv);
        }
        total_illegal_moves += illegal_in_this_game;

        std::printf("[Game %d] ply=%d (hit_limit=%s) illegal_moves=%d\n", g, outcome.ply_count,
                    outcome.ply_count == cfg.max_plies ? "YES" : "no", illegal_in_this_game);
    }

    std::printf("\nGames that hit the ply limit: %d/%d\n", games_hit_ply_limit, N_GAMES);
    std::printf(total_illegal_moves == 0
                     ? "\nOK: no illegal moves replayed — the tree isn't reused across games.\n"
                     : "\nFAILED: illegal moves detected — the stale tree was reused.\n");

    return total_illegal_moves == 0 ? 0 : 1;
}
