// Benchmarks of the engine's parts and of whole self-play.
//
// Usage:
//   bench encode   - encoder throughput: encode_current_only (18 planes) vs
//                    encode_position_stm (PRODUCTION: history+rep.+canon), with
//                    the slowdown factor introduced by the history planes
//   bench mcts     - pure MCTS simulations/sec (HeuristicEvaluator, C++ overhead)
//   bench engine   - InferenceEngine round-trip with FakeBackend (ceiling of
//                    queue/threading overhead, no real GPU)
//   bench gpu      - network GPU throughput at various batch sizes (requires
//                    WITH_LIBTORCH and --weights-jit <path>)
//   bench selfplay - END-TO-END throughput of the full self-play cycle
//                    (games/hour + estimate for 1M games + bottleneck).
//                    Options: --backend heuristic|material|libtorch
//                             --n-games N --n-threads N
//                             --max-batch N --flush-us N
//                             --weights-jit <path> --device cuda --fp16 true
//                    NOT included in 'all' (takes longer).
//   bench all      - encode+mcts+engine (+gpu if WITH_LIBTORCH)

#include "chess_position.hpp"
#include "engine_init.hpp"
#include "encoder.hpp"
#include "evaluator_material.hpp"
#include "heuristic_evaluator.hpp"
#include "mcts_tree.hpp"
#include "mcts_search.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "selfplay_worker.hpp"
#include "fake_backend.hpp"

#ifdef WITH_LIBTORCH
#include "libtorch_backend.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include "feature_config.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

void hr(const std::string& label) {
    std::printf("\n%s\n%s\n", std::string(62, '-').c_str(), label.c_str());
    std::printf("%s\n", std::string(62, '-').c_str());
}

// ---------------------------------------------------------------------------
// bench encode
// ---------------------------------------------------------------------------
void bench_encode() {
    hr("1. BOARD ENCODING");

    // Builds a position with real HISTORY (essential for measuring the true
    // production encoder: history planes + repetition scan + canon.).
    // More than HISTORY_LEN moves are played so the history planes are all
    // populated, and it's ensured that the game ends with BLACK to move to
    // also exercise the canonicalization path (the most expensive one).
    ChessPosition pos;
    pos.reset();
    uint32_t rng = 0x9E3779B9u;
    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int m = 0; m < feature::HISTORY_LEN + 12; m++) {
        auto legal = pos.legal_moves();
        if (legal.count == 0) { pos.reset(); m = -1; continue; }
        pos.push(index_to_move(legal.moves[nxt() % legal.count]));
    }
    if (pos.state().side_to_move != 1) {  // forces Black to move (canonical path)
        auto legal = pos.legal_moves();
        if (legal.count > 0) pos.push(index_to_move(legal.moves[0]));
    }

    std::array<float, feature::FEATURE_SIZE> feats{};
    constexpr int WARMUP = 2000, ITERS = 200000;

    // 1a. Current block only (18 planes) — baseline of the "light" encode.
    for (int i = 0; i < WARMUP; i++) encoder::encode_current_only(pos.state(), &feats);
    auto t0 = Clock::now();
    for (int i = 0; i < ITERS; i++) encoder::encode_current_only(pos.state(), &feats);
    double s1 = elapsed_s(t0, Clock::now());

    // 1b. PRODUCTION encoder: encode_position_stm (INPUT_PLANES planes,
    //     history + repetitions + 50-move + canonicalization of the whole stack).
    for (int i = 0; i < WARMUP; i++) encoder::encode_position_stm(pos, &feats);
    t0 = Clock::now();
    for (int i = 0; i < ITERS; i++) encoder::encode_position_stm(pos, &feats);
    double s2 = elapsed_s(t0, Clock::now());

    std::printf("  encode_current_only (18 planes)                    : %10.0f enc/s\n", ITERS / s1);
    std::printf("  encode_position_stm (%d planes, history+rep.+canon) : %10.0f enc/s  [PRODUCTION]\n",
                feature::INPUT_PLANES, ITERS / s2);
    std::printf("  history cost (HISTORY_LEN=%d): %.1fx slower than the current block alone\n",
                feature::HISTORY_LEN, s2 / s1);
}

// ---------------------------------------------------------------------------
// bench mcts — pure C++ sims/sec (no GPU), HeuristicEvaluator backend
// ---------------------------------------------------------------------------
void bench_mcts() {
    hr("2. MCTS SIMS/SEC  (HeuristicEvaluator, pure C++ overhead)");

    HeuristicEvaluator evaluator(/*cycle=*/1);
    SearchConfig cfg;
    cfg.n_simulations = 800;
    cfg.c_puct = 1.25f;
    cfg.max_depth = 64;
    cfg.pw_c = 3.0f;
    cfg.pw_alpha = 0.5f;
    cfg.early_stop_enabled = false;  // to always measure the same number of sims

    constexpr int N_POSITIONS = 8;
    std::printf("  %6s  %8s  %10s\n", "pos", "ms", "sims/s");

    std::vector<double> times;
    for (int i = 0; i < N_POSITIONS; i++) {
        ChessPosition pos;
        pos.reset();
        MctsTree tree(1000 + i);
        for (int k = 0; k < i * 4; k++) {
            auto legal = pos.legal_moves();
            if (legal.count == 0) break;
            pos.push(index_to_move(legal.moves[0]));
        }

        auto t0 = Clock::now();
        auto res = mcts::choose_move(tree, pos, evaluator, cfg, /*explore=*/false);
        auto t1 = Clock::now();
        double s = elapsed_s(t0, t1);
        times.push_back(s);

        std::printf("  %6d  %8.1f  %10.0f\n", i + 1, s * 1000.0, res.stats.nodes_visited / s);
    }
    double total = std::accumulate(times.begin(), times.end(), 0.0);
    std::printf("\n  Overall average: %.0f sims/s  (%d positions x %d sims)\n",
                N_POSITIONS * cfg.n_simulations / total, N_POSITIONS, cfg.n_simulations);
}

// ---------------------------------------------------------------------------
// bench engine — InferenceEngine round-trip with FakeBackend at various
// parallelism levels. Measures the ceiling of queue/threading overhead
// (without real GPU cost).
// ---------------------------------------------------------------------------
void bench_engine() {
    hr("3. INFERENCE ENGINE ROUND-TRIP  (FakeBackend, no real GPU)");

    for (int n_threads : {1, 4, 8, 16, 22}) {
        auto backend = std::make_unique<FakeBackend>(std::chrono::microseconds(300));  // ~typical forward pass latency
        InferenceEngine engine(std::move(backend), /*max_batch=*/256, /*flush_us=*/300);
        engine.start();

        constexpr int REQ_PER_THREAD = 500;
        std::atomic<long long> total_requests{0};

        auto t0 = Clock::now();
        std::vector<std::thread> workers;
        for (int t = 0; t < n_threads; t++) {
            workers.emplace_back([&]() {
                InferenceRequest req;
                req.n_legal = 20;
                for (int i = 0; i < 20; i++) req.legal_from_to[i] = static_cast<uint16_t>(i);
                for (int r = 0; r < REQ_PER_THREAD; r++) {
                    engine.submit_and_wait(&req);
                    total_requests.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& w : workers) w.join();
        auto t1 = Clock::now();
        engine.stop();

        double s = elapsed_s(t0, t1);
        long long n = total_requests.load();
        std::printf("  threads=%3d  requests=%6lld  %.3fs  ->  %10.0f req/s\n", n_threads, n, s, n / s);
    }
}

#ifdef WITH_LIBTORCH
// ---------------------------------------------------------------------------
// bench gpu — real throughput at various batch sizes (requires LibTorch + weights)
// ---------------------------------------------------------------------------
void bench_gpu(const std::string& weights_jit, const std::string& device, bool fp16) {
    hr("4. GPU INFERENCE THROUGHPUT  (LibTorchBackend)");
    if (weights_jit.empty()) {
        std::printf("  [skip] needs --weights-jit <path to *_jit.pt>\n");
        return;
    }

    LibTorchBackend backend(weights_jit, device, fp16);
    std::printf("  %6s  %10s  %10s\n", "batch", "ms", "pos/s");

    for (int bs : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
        std::vector<float> feats(static_cast<size_t>(bs) * feature::FEATURE_SIZE, 0.0f);
        std::vector<float> from_logits(static_cast<size_t>(bs) * 64);
        std::vector<float> delta_logits(static_cast<size_t>(bs) * 64 * 64);
        std::vector<float> values(bs);

        constexpr int WARMUP = 10, RUNS = 50;
        for (int i = 0; i < WARMUP; i++)
            backend.forward(feats.data(), bs, from_logits.data(), delta_logits.data(), values.data());

        auto t0 = Clock::now();
        for (int i = 0; i < RUNS; i++)
            backend.forward(feats.data(), bs, from_logits.data(), delta_logits.data(), values.data());
        auto t1 = Clock::now();

        double s = elapsed_s(t0, t1) / RUNS;
        std::printf("  %6d  %10.3f  %10.0f\n", bs, s * 1000.0, bs / s);
    }
}
#endif

// ---------------------------------------------------------------------------
// bench selfplay — END-TO-END throughput of the full self-play cycle (MCTS +
// encode + inference + queue + dataset): this is the number that determines
// how long a real run takes and reveals the bottleneck (CPU vs GPU). Backend
// heuristic/material (CPU, everywhere) or libtorch (real GPU, WITH_LIBTORCH + weights).
// ---------------------------------------------------------------------------
void bench_selfplay(const std::string& backend, const std::string& weights_jit,
                    const std::string& device, bool fp16, int n_games, int n_threads,
                    int max_batch, int flush_us) {
    hr("5. SELF-PLAY END-TO-END  (games/hour, backend='" + backend + "')");
    if (n_threads < 1) n_threads = 1;

    std::unique_ptr<InferenceEngine> engine;
#ifdef WITH_LIBTORCH
    if (backend == "libtorch") {
        if (weights_jit.empty()) { std::printf("  [error] backend libtorch requires --weights-jit\n"); return; }
        engine = std::make_unique<InferenceEngine>(
            std::make_unique<LibTorchBackend>(weights_jit, device, fp16), max_batch, flush_us);
        engine->start();
        std::printf("  max batch = %d, flush = %d us\n", max_batch, flush_us);
    }
#else
    if (backend == "libtorch") { std::printf("  [skip] backend libtorch requires a build with -DWITH_LIBTORCH=ON.\n"); return; }
    (void)weights_jit; (void)device; (void)fp16; (void)max_batch; (void)flush_us;
#endif

    // Search parameters identical to a production EXPLORE phase (see
    // conductor.py::CFG_EXPLORE), but with early stop, opening book and
    // resign DISABLED so every game does the same, reproducible amount of
    // work. All three SHORTEN games in production, so the games/hour printed
    // below is a conservative lower bound, not a steady-state figure.
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 400;
    cfg.mcts_cfg.c_puct = 1.5f;
    cfg.mcts_cfg.max_depth = 64;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.mcts_cfg.root_dirichlet_alpha = 0.3f;
    cfg.mcts_cfg.root_dirichlet_eps = 0.25f;
    cfg.mcts_cfg.early_stop_enabled = false;
    cfg.use_mcts = true;
    cfg.max_plies = 200;
    cfg.open_policy_plies = 8;
    cfg.use_opening_book = false;
    cfg.quickdraw_halfmoves = 120;
    cfg.resign_enable = false;
    cfg.max_samples_per_game = 180;

    auto make_eval = [&]() -> std::unique_ptr<IEvaluator> {
        if (backend == "material") return std::make_unique<MaterialEvaluator>();
#ifdef WITH_LIBTORCH
        if (backend == "libtorch") return std::make_unique<InferenceEngineEvaluator>(*engine, cfg.mcts_cfg.leaf_batch_size);
#endif
        return std::make_unique<HeuristicEvaluator>(/*cycle=*/1);  // default
    };

    std::atomic<int> next_game{0}, games_done{0};
    std::atomic<long long> total_samples{0}, total_plies{0};

    auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; t++) {
        pool.emplace_back([&, t]() {
            auto eval = make_eval();
            SelfPlayWorker worker(*eval, 42ULL + static_cast<uint64_t>(t) * 7919ULL);
            while (true) {
                int g = next_game.fetch_add(1);
                if (g >= n_games) break;
                auto o = worker.play_one_game(cfg, 1000ULL + static_cast<uint64_t>(g) * 1000003ULL);
                total_samples += o.arrays.n;
                total_plies += o.ply_count;
                games_done.fetch_add(1);
            }
        });
    }
    for (auto& th : pool) th.join();
    double s = elapsed_s(t0, Clock::now());
#ifdef WITH_LIBTORCH
    if (engine) engine->stop();
#endif

    int gd = games_done.load();
    if (gd == 0 || s <= 0.0) { std::printf("  no game completed.\n"); return; }
    double gps = gd / s;
    std::printf("  %d games, %d threads, n_sim=%d, %.1fs\n", gd, n_threads, cfg.mcts_cfg.n_simulations, s);
    std::printf("  games/s = %.2f    games/hour = %.0f\n", gps, gps * 3600.0);
    std::printf("  avg plies/game = %.0f    samples/s = %.0f\n",
                static_cast<double>(total_plies.load()) / gd, static_cast<double>(total_samples.load()) / s);
    std::printf("  -> ESTIMATE for 1,000,000 games: %.1f hours (%.2f days)\n",
                1e6 / gps / 3600.0, 1e6 / gps / 3600.0 / 24.0);
}

}  // namespace

int main(int argc, char** argv) {
    init_engine_tables();

    std::vector<std::string> args(argv + 1, argv + argc);
    std::string target = args.empty() ? "all" : args[0];

    std::string weights_jit, device = "cuda", backend = "heuristic";
    bool fp16 = true;
    int n_games = 40, n_threads = static_cast<int>(std::thread::hardware_concurrency());
    int max_batch = 8192, flush_us = 1000;  // selfplay_engine's defaults
    for (size_t i = 1; i + 1 < args.size(); i++) {
        if (args[i] == "--max-batch") max_batch = std::atoi(args[i + 1].c_str());
        if (args[i] == "--flush-us") flush_us = std::atoi(args[i + 1].c_str());
        if (args[i] == "--weights-jit") weights_jit = args[i + 1];
        if (args[i] == "--device") device = args[i + 1];
        if (args[i] == "--fp16") fp16 = (args[i + 1] == "true");
        if (args[i] == "--backend") backend = args[i + 1];
        if (args[i] == "--n-games") n_games = std::atoi(args[i + 1].c_str());
        if (args[i] == "--n-threads") n_threads = std::atoi(args[i + 1].c_str());
    }

    if (target == "encode" || target == "all") bench_encode();
    if (target == "mcts" || target == "all") bench_mcts();
    if (target == "engine" || target == "all") bench_engine();
#ifdef WITH_LIBTORCH
    if (target == "gpu" || target == "all") bench_gpu(weights_jit, device, fp16);
#else
    if (target == "gpu") std::printf("\n[skip] 'gpu' requires a build with -DWITH_LIBTORCH=ON.\n");
#endif
    // 'selfplay' is NOT in 'all' (it takes longer): must be requested explicitly.
    if (target == "selfplay")
        bench_selfplay(backend, weights_jit, device, fp16, n_games, n_threads, max_batch, flush_us);

    std::printf("\n%s\n  Done.\n", std::string(62, '-').c_str());
    return 0;
}
