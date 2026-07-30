// Concurrency validation of InferenceEngine,
// using FakeBackend (no LibTorch/GPU dependency) — this is the riskiest part
// of the rewrite (multiple threads, lock-free queue, per-request wakeup
// handshake) and the one that CAN be thoroughly validated without a GPU,
// unlike the real LibTorch backend (libtorch_backend.cpp), which needs
// LibTorch installed to compile.
//
// Test A: direct multi-threaded stress on InferenceEngine, without MCTS.
// Test B: full production architecture — N workers (each with its own
//         ChessPosition/MctsTree/InferenceEngineEvaluator, as in the
//         self-play threads) sharing a SINGLE InferenceEngine, exactly as
//         in production.

#include "chess_position.hpp"
#include "engine_init.hpp"
#include "mcts_tree.hpp"
#include "mcts_search.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "fake_backend.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <memory>
#include <random>
#include <thread>
#include <vector>

static bool move_is_legal(const ChessPosition& pos, const Move& m) {
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++)
        if (index_to_move(legal.moves[i]) == m) return true;
    return false;
}

static bool test_a_direct_stress() {
    auto backend = std::make_unique<FakeBackend>(std::chrono::microseconds(50));
    InferenceEngine engine(std::move(backend), /*max_batch=*/64, /*flush_us=*/200);
    engine.start();

    constexpr int N_THREADS = 16;
    constexpr int N_REQ_PER_THREAD = 200;
    std::atomic<int> failures{0};
    std::atomic<int> completed{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < N_THREADS; t++) {
        workers.emplace_back([&, t]() {
            std::mt19937 rng(1000 + t);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (int r = 0; r < N_REQ_PER_THREAD; r++) {
                InferenceRequest req;
                for (auto& v : req.features) v = dist(rng);
                req.n_legal = 5;
                for (int i = 0; i < 5; i++) req.legal_from_to[i] = static_cast<uint16_t>(i * 65);
                req.perspective = (r % 2 == 0) ? 1 : -1;

                engine.submit_and_wait(&req);

                bool ok = std::isfinite(req.out_value);
                float sum = 0.0f;
                for (int i = 0; i < 5; i++) {
                    if (!std::isfinite(req.out_probs[i]) || req.out_probs[i] < 0.0f) ok = false;
                    sum += req.out_probs[i];
                }
                if (std::fabs(sum - 1.0f) > 1e-3f) ok = false;

                if (!ok) failures.fetch_add(1);
                completed.fetch_add(1);
            }
        });
    }
    for (auto& w : workers) w.join();
    engine.stop();

    bool ok = (failures.load() == 0) && (completed.load() == N_THREADS * N_REQ_PER_THREAD);
    std::printf("[Test A] Direct InferenceEngine stress (%d threads x %d requests): %s  (failed=%d, completed=%d/%d)\n",
                N_THREADS, N_REQ_PER_THREAD, ok ? "OK" : "FAILED", failures.load(), completed.load(),
                N_THREADS * N_REQ_PER_THREAD);
    return ok;
}

static bool test_b_concurrent_mcts_workers() {
    auto backend = std::make_unique<FakeBackend>(std::chrono::microseconds(100));
    InferenceEngine engine(std::move(backend), /*max_batch=*/128, /*flush_us=*/300);
    engine.start();

    SearchConfig cfg;
    cfg.n_simulations = 100;
    cfg.c_puct = 1.5f;
    cfg.max_depth = 24;
    cfg.pw_c = 3.0f;
    cfg.pw_alpha = 0.5f;
    cfg.policy_temperature = 1.0f;
    cfg.root_dirichlet_alpha = 0.3f;
    cfg.root_dirichlet_eps = 0.25f;
    cfg.early_stop_enabled = false;

    constexpr int N_WORKERS = 12;
    constexpr int PLIES_PER_WORKER = 15;
    std::atomic<int> failures{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < N_WORKERS; t++) {
        workers.emplace_back([&, t]() {
            ChessPosition pos; pos.reset();
            MctsTree tree(2000 + t);
            InferenceEngineEvaluator evaluator(engine, /*max_batch_wave=*/8);

            for (int ply = 0; ply < PLIES_PER_WORKER; ply++) {
                if (pos.done()) break;
                auto res = mcts::choose_move(tree, pos, evaluator, cfg, true);
                if (!move_is_legal(pos, res.move)) {
                    failures.fetch_add(1);
                    break;
                }
                pos.push(res.move);
            }
        });
    }
    for (auto& w : workers) w.join();
    engine.stop();

    bool ok = (failures.load() == 0);
    std::printf("[Test B] %d concurrent MCTS workers on a shared InferenceEngine (%d plies each): %s\n",
                N_WORKERS, PLIES_PER_WORKER, ok ? "OK" : "FAILED");
    return ok;
}

int main() {
    init_engine_tables();

    bool ok_a = test_a_direct_stress();
    bool ok_b = test_b_concurrent_mcts_workers();

    bool all_ok = ok_a && ok_b;
    std::printf(all_ok ? "\nAll concurrency tests passed.\n" : "\nSOME TESTS FAILED.\n");
    return all_ok ? 0 : 1;
}
