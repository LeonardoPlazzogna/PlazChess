// Structural validation of the MCTS port.
//
// NOTE ON SCOPE: this uses MaterialEvaluator (material + uniform priors),
// not a real neural network — so it isn't a direct "parity" comparison with
// the Python/C prototype (that requires the LibTorch inference engine, the
// only way to get truly comparable policy_fn/value_fn). This
// test instead checks the algorithm's STRUCTURAL CORRECTNESS: determinism,
// legality of the chosen moves, non-negative search entropy, and root policy
// normalization.

#include "chess_position.hpp"
#include "engine_init.hpp"
#include "mcts_tree.hpp"
#include "mcts_search.hpp"
#include "evaluator_material.hpp"
#include <cstdio>
#include <cmath>

static bool move_is_legal(const ChessPosition& pos, const Move& m) {
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++)
        if (index_to_move(legal.moves[i]) == m) return true;
    return false;
}

int main() {
    init_engine_tables();

    SearchConfig cfg;
    cfg.n_simulations = 200;
    cfg.c_puct = 1.5f;
    cfg.max_depth = 32;
    cfg.pw_c = 3.0f;
    cfg.pw_alpha = 0.5f;
    cfg.policy_temperature = 1.0f;
    cfg.root_dirichlet_alpha = 0.0f;
    cfg.root_dirichlet_eps = 0.0f;
    cfg.early_stop_enabled = false;

    MaterialEvaluator evaluator;
    bool all_ok = true;

    // Test 1: determinism with explore=false (no noise/random sampling)
    {
        ChessPosition pos; pos.reset();
        MctsTree tree1(42), tree2(42);
        auto r1 = mcts::choose_move(tree1, pos, evaluator, cfg, false);
        auto r2 = mcts::choose_move(tree2, pos, evaluator, cfg, false);
        bool ok = (r1.move == r2.move);
        std::printf("[Test 1] Determinism (explore=false):        %s  (move=%d,%d,%d,%d)\n",
                    ok ? "OK" : "FAILED", r1.move.fr, r1.move.fc, r1.move.tr, r1.move.tc);
        all_ok = all_ok && ok;
    }

    // Test 2: moves always legal + invariants (entropy>=0) over a simulated game
    {
        ChessPosition pos; pos.reset();
        MctsTree tree(123);
        bool ok = true;
        int plies = 0;
        for (; plies < 60; plies++) {
            if (pos.done()) break;
            auto res = mcts::choose_move(tree, pos, evaluator, cfg, true);
            if (!move_is_legal(pos, res.move)) {
                ok = false;
                std::printf("  illegal move at ply %d: (%d,%d,%d,%d)\n", plies,
                            res.move.fr, res.move.fc, res.move.tr, res.move.tc);
                break;
            }
            if (res.stats.search_entropy < -1e-4f) {
                ok = false;
                std::printf("  negative entropy at ply %d: %f\n", plies, res.stats.search_entropy);
            }
            pos.push(res.move);
        }
        std::printf("[Test 2] Legal moves + invariants (%d plies simulated): %s\n", plies, ok ? "OK" : "FAILED");
        all_ok = all_ok && ok;
    }

    // Test 3: get_root_policy produces a valid normalized distribution
    {
        ChessPosition pos; pos.reset();
        MctsTree tree(7);
        mcts::choose_move(tree, pos, evaluator, cfg, true);   // warms up the tree
        auto res2 = mcts::choose_move(tree, pos, evaluator, cfg, true);
        pos.push(res2.move);

        auto policy_soft = mcts::get_root_policy(tree, 1.0f);
        auto policy_hard = mcts::get_root_policy(tree, 0.0f);

        bool ok = true;
        if (!policy_soft.empty()) {
            float sum = 0.0f;
            for (auto& [mv, p] : policy_soft) sum += p;
            if (std::fabs(sum - 1.0f) > 1e-3f) {
                ok = false;
                std::printf("  probability sum (tau=1.0) = %f, expected ~1.0\n", sum);
            }
        }
        if (!policy_hard.empty()) {
            int num_ones = 0;
            for (auto& [mv, p] : policy_hard) if (p > 0.5f) num_ones++;
            if (num_ones != 1) {
                ok = false;
                std::printf("  policy_hard (tau=0) is not one-hot: %d moves with p>0.5\n", num_ones);
            }
        }
        std::printf("[Test 3] get_root_policy normalized (%zu moves):     %s\n",
                    policy_soft.size(), ok ? "OK" : "FAILED");
        all_ok = all_ok && ok;
    }

    // Test 4: two complete games (explore=true) without crashing, until checkmate/draw or ply limit
    {
        bool ok = true;
        for (int game = 0; game < 2 && ok; game++) {
            ChessPosition pos; pos.reset();
            MctsTree tree(1000 + game);
            int ply = 0;
            for (; ply < 150; ply++) {
                if (pos.done()) break;
                auto res = mcts::choose_move(tree, pos, evaluator, cfg, true);
                if (!move_is_legal(pos, res.move)) { ok = false; break; }
                pos.push(res.move);
            }
            std::printf("  game %d: ended after %d plies (done=%s)\n", game, ply, pos.done() ? "true" : "false (ply limit)");
        }
        std::printf("[Test 4] Complete games without crashing:                %s\n", ok ? "OK" : "FAILED");
        all_ok = all_ok && ok;
    }

    std::printf(all_ok ? "\nAll MCTS structural tests passed.\n"
                        : "\nSOME TESTS FAILED.\n");
    return all_ok ? 0 : 1;
}
