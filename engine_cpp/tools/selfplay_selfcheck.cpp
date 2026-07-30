// Structural validation of SelfPlayWorker, with MaterialEvaluator
// (no LibTorch/GPU dependency): game loop, opening book, resign, quickdraw,
// PF/PD/Z construction, sub-sampling, dataset writing. As with previous
// phases, this is not a parity comparison with the existing Python/C engine
// (that requires a real network, i.e. the production backend).

#include "selfplay_worker.hpp"
#include "evaluator_material.hpp"
#include "engine_init.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

int main() {
    init_engine_tables();

    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/123);

    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 64;
    cfg.mcts_cfg.c_puct = 1.5f;
    cfg.mcts_cfg.max_depth = 24;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.mcts_cfg.root_dirichlet_alpha = 0.3f;
    cfg.mcts_cfg.root_dirichlet_eps = 0.25f;
    cfg.mcts_cfg.early_stop_enabled = true;
    cfg.mcts_cfg.early_stop_check_every = 15;
    cfg.mcts_cfg.early_stop_min_visits = 32;
    cfg.mcts_cfg.early_stop_best_ratio = 0.75f;
    cfg.use_mcts = true;
    cfg.max_plies = 60;
    cfg.open_policy_plies = 4;
    cfg.use_opening_book = true;
    cfg.book_plies = 12;
    cfg.book_prob = 0.6f;
    cfg.quickdraw_halfmoves = 60;
    cfg.resign_enable = true;
    cfg.resign_after_plies = 10;
    cfg.resign_value = -0.90f;
    cfg.resign_consec_ply = 4;
    cfg.draw_penalty = 0.12f;
    cfg.policy_smooth_eps = 0.03f;
    cfg.policy_eps = 0.01f;
    cfg.max_samples_per_game = 30;
    cfg.skip_late_shuffle_threshold = 70;

    bool all_ok = true;
    dataset_writer::GameArrays combined;

    for (int g = 0; g < 3; g++) {
        auto outcome = worker.play_one_game(cfg, /*game_seed=*/1000 + g);
        bool ok = true;
        int n = outcome.arrays.n;

        if (n <= 0) { ok = false; std::printf("  game %d: 0 samples saved\n", g); }
        if (n > cfg.max_samples_per_game) {
            ok = false;
            std::printf("  game %d: %d samples > max %d\n", g, n, cfg.max_samples_per_game);
        }

        for (int i = 0; i < n && ok; i++) {
            float z = outcome.arrays.Z[i];
            if (!std::isfinite(z) || std::fabs(z) > 1.0f + 1e-3f) {
                ok = false;
                std::printf("  Z out of range: %f\n", z);
            }

            float pf_sum = 0.0f;
            for (int f = 0; f < 64; f++) pf_sum += outcome.arrays.PF[static_cast<size_t>(i) * 64 + f];
            if (std::fabs(pf_sum - 1.0f) > 1e-2f) {
                ok = false;
                std::printf("  PF not normalized: sum=%f\n", pf_sum);
            }

            for (int f = 0; f < 64; f++) {
                float pfv = outcome.arrays.PF[static_cast<size_t>(i) * 64 + f];
                if (pfv < 1e-6f) continue;
                float row_sum = 0.0f;
                for (int t = 0; t < 64; t++)
                    row_sum += outcome.arrays.PD[static_cast<size_t>(i) * 64 * 64 + static_cast<size_t>(f) * 64 + t];
                if (std::fabs(row_sum - 1.0f) > 1e-2f) {
                    ok = false;
                    std::printf("  PD row %d not normalized to 1: sum=%f (PF[f]=%f)\n", f, row_sum, pfv);
                }
            }
        }

        std::printf("[Game %d] termination=%s winner=%d ply=%d samples=%d: %s\n", g,
                    game_rules::termination_name(outcome.termination), outcome.winner, outcome.ply_count, n,
                    ok ? "OK" : "FAILED");
        all_ok = all_ok && ok;

        combined.n += n;
        combined.X.insert(combined.X.end(), outcome.arrays.X.begin(), outcome.arrays.X.end());
        combined.Z.insert(combined.Z.end(), outcome.arrays.Z.begin(), outcome.arrays.Z.end());
        combined.PF.insert(combined.PF.end(), outcome.arrays.PF.begin(), outcome.arrays.PF.end());
        combined.PD.insert(combined.PD.end(), outcome.arrays.PD.begin(), outcome.arrays.PD.end());
        combined.M.insert(combined.M.end(), outcome.arrays.M.begin(), outcome.arrays.M.end());
    }

    try {
        dataset_writer::save_npz_atomic("selfplay_selfcheck_out.npz", combined);
        std::printf("[Dataset] wrote selfplay_selfcheck_out.npz (%d total samples)\n", combined.n);
    } catch (const std::exception& e) {
        std::printf("[Dataset] EXCEPTION: %s\n", e.what());
        all_ok = false;
    }

    std::printf(all_ok ? "\nAll self-play tests passed.\n" : "\nSOME TESTS FAILED.\n");
    return all_ok ? 0 : 1;
}
