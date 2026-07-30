// "selfplay_engine" CLI executable: entry point of the C++ self-play
// pipeline. Invoked by the Python conductor once per phase per cycle
// (--mode explore / --mode arena), replacing the ProcessPoolExecutor the
// Python prototype recreated on every cycle.
//
// NOTE ON THE CLI: instead of a --search-config <json>, SearchConfig's
// fields are exposed directly as CLI flags
// (--n-simulations, --c-puct, etc.) to avoid vendoring a JSON parser — a
// functionally equivalent choice, the Python conductor generates the flag
// list instead of a JSON file.

#include "arena_worker.hpp"
#include "dataset_writer.hpp"
#include "engine_init.hpp"
#include "evaluator_material.hpp"
#include "heuristic_evaluator.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "pgn.hpp"
#include "selfplay_worker.hpp"
#include "syzygy.hpp"

#ifdef WITH_LIBTORCH
#include "libtorch_backend.hpp"
#endif

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------
class Args {
public:
    Args(int argc, char** argv) : argc_(argc), argv_(argv) {}

    std::string str(const std::string& flag, const std::string& def) const {
        for (int i = 1; i + 1 < argc_; i++)
            if (flag == argv_[i]) return argv_[i + 1];
        return def;
    }
    // FIXED BUG: atoi/atof on a non-numeric string silently return 0,
    // indistinguishable from a real "0" passed intentionally. A malformed
    // flag (e.g. --n-simulations with a non-numeric value due to a
    // generation bug on the Python conductor side) was therefore silently
    // accepted as 0 instead of failing loudly — for --n-simulations this
    // makes the MCTS search explore nothing, up to silently corrupting the
    // board (see choose_move: sample_from_visits returns nullptr, the
    // resulting move stays the default Move{} instead of a real move). Here
    // strtol/strtod is used with explicit error checking (no character
    // consumed, or leftover non-numeric characters): a flag that's PRESENT
    // but malformed is now an immediate fatal error, no longer a silent
    // default — "absent flag" (uses def) remains instead a normal case, not
    // an error.
    int integer(const std::string& flag, int def) const {
        std::string v = str(flag, "");
        if (v.empty()) return def;
        errno = 0;
        char* end = nullptr;
        long parsed = std::strtol(v.c_str(), &end, 10);
        if (end == v.c_str() || *end != '\0' || errno == ERANGE) fail_parse(flag, v, "integer");
        return static_cast<int>(parsed);
    }
    float real(const std::string& flag, float def) const {
        std::string v = str(flag, "");
        if (v.empty()) return def;
        errno = 0;
        char* end = nullptr;
        float parsed = std::strtof(v.c_str(), &end);
        if (end == v.c_str() || *end != '\0' || errno == ERANGE) fail_parse(flag, v, "number");
        return parsed;
    }
    bool boolean(const std::string& flag, bool def) const {
        std::string v = str(flag, "");
        if (v.empty()) return def;
        return v == "1" || v == "true" || v == "True";
    }
    uint64_t u64(const std::string& flag, uint64_t def) const {
        std::string v = str(flag, "");
        if (v.empty()) return def;
        errno = 0;
        char* end = nullptr;
        uint64_t parsed = std::strtoull(v.c_str(), &end, 10);
        if (end == v.c_str() || *end != '\0' || errno == ERANGE) fail_parse(flag, v, "unsigned integer");
        return parsed;
    }

private:
    [[noreturn]] static void fail_parse(const std::string& flag, const std::string& v, const std::string& kind) {
        std::fprintf(stderr, "[selfplay_engine] value is not a valid %s for %s: '%s'\n", kind.c_str(), flag.c_str(), v.c_str());
        std::exit(1);
    }

    int argc_;
    char** argv_;
};

SearchConfig parse_search_config(const Args& a, const std::string& prefix) {
    SearchConfig cfg;
    cfg.n_simulations = a.integer("--" + prefix + "n-simulations", 400);
    cfg.c_puct = a.real("--" + prefix + "c-puct", 1.5f);
    cfg.max_depth = a.integer("--" + prefix + "max-depth", 64);
    cfg.pw_c = a.real("--" + prefix + "pw-c", 3.0f);
    cfg.pw_alpha = a.real("--" + prefix + "pw-alpha", 0.5f);
    // See the note on batch_size in mcts_search.cpp::choose_move: raised to
    // 32 as a hypothesis (thread architecture instead of multiprocess IPC),
    // but the end-to-end gain (games/hour, not just the backend's isolated
    // throughput) hasn't been compared yet on a dedicated GPU — hence the
    // CLI flag instead of a constant, so it can be measured without recompiling.
    cfg.leaf_batch_size = a.integer("--" + prefix + "leaf-batch-size", 32);
    cfg.policy_temperature = a.real("--" + prefix + "policy-temperature", 1.0f);
    cfg.root_dirichlet_alpha = a.real("--" + prefix + "root-dirichlet-alpha", 0.0f);
    cfg.root_dirichlet_eps = a.real("--" + prefix + "root-dirichlet-eps", 0.25f);
    cfg.early_stop_enabled = a.boolean("--" + prefix + "early-stop-enabled", true);
    cfg.early_stop_check_every = a.integer("--" + prefix + "early-stop-check-every", 15);
    cfg.early_stop_min_visits = a.integer("--" + prefix + "early-stop-min-visits", 50);
    cfg.early_stop_best_ratio = a.real("--" + prefix + "early-stop-best-ratio", 0.75f);
    cfg.repeat_penalty_at_root = a.real("--" + prefix + "repeat-penalty-at-root", 0.15f);
    return cfg;
}

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------
std::unique_ptr<IModelBackend> make_backend(const std::string& backend, const std::string& weights_jit,
                                             const std::string& device, bool fp16) {
    if (backend == "libtorch") {
#ifdef WITH_LIBTORCH
        // FIXED BUG: before this change, a missing or wrong --weights-jit
        // went unchecked all the way to torch::jit::load(), which throws
        // c10::Error — never caught between here and main(), so the process
        // would terminate with std::terminate() (a cryptic crash) instead of
        // the clean message + exit(1) already used above for unknown
        // --backend/--mode. On a multi-day automated run, a wrong path
        // generated by the Python conductor (e.g. a cycle starting before
        // the weights are written) must fail with a readable error, not with
        // a random C++ dump in the middle of the night.
        if (weights_jit.empty()) {
            std::fprintf(stderr, "[selfplay_engine] backend 'libtorch' requires --weights-jit "
                                  "(no path provided).\n");
            std::exit(1);
        }
        if (!std::filesystem::exists(weights_jit)) {
            std::fprintf(stderr, "[selfplay_engine] --weights-jit not found: '%s'\n", weights_jit.c_str());
            std::exit(1);
        }
        try {
            return std::make_unique<LibTorchBackend>(weights_jit, device, fp16);
        } catch (const std::exception& e) {
            // The file exists but torch::jit::load()/module.to(device) can
            // still fail (corrupted format, incompatible TorchScript
            // version, CUDA device unavailable) — this must also be
            // reported cleanly instead of propagating up to
            // std::terminate().
            std::fprintf(stderr, "[selfplay_engine] unable to load '%s' (device=%s): %s\n",
                          weights_jit.c_str(), device.c_str(), e.what());
            std::exit(1);
        }
#else
        std::fprintf(stderr, "[selfplay_engine] backend 'libtorch' requested but the binary was "
                              "compiled without WITH_LIBTORCH.\n");
        std::exit(1);
#endif
    }
    std::fprintf(stderr, "[selfplay_engine] unknown backend '%s' for InferenceEngine.\n", backend.c_str());
    std::exit(1);
}

// Creates the IEvaluator for a worker thread. For "heuristic"/"material"
// each thread has its own independent instance (no concurrency to manage).
// For "libtorch" all threads share the same InferenceEngine (sole owner of
// the GPU) via a thread-local InferenceEngineEvaluator.
struct EvaluatorFactory {
    std::string backend;
    int cycle;
    InferenceEngine* shared_engine = nullptr;  // only for "libtorch" backend
    // Must match SearchConfig::leaf_batch_size of the cfg used by the
    // workers that will consume this evaluator (read from CLI, see
    // parse_search_config) — no longer a constant manually duplicated
    // between here and mcts_search.cpp::choose_move.
    int leaf_batch_size = 32;

    std::unique_ptr<IEvaluator> make() const {
        if (backend == "heuristic") return std::make_unique<HeuristicEvaluator>(cycle);
        if (backend == "material") return std::make_unique<MaterialEvaluator>();
        if (backend == "libtorch") return std::make_unique<InferenceEngineEvaluator>(*shared_engine, leaf_batch_size);
        std::fprintf(stderr, "[selfplay_engine] unknown evaluator backend: %s\n", backend.c_str());
        std::exit(1);
    }
};

// ---------------------------------------------------------------------------
// EXPLORE mode
// ---------------------------------------------------------------------------
void run_explore(const Args& a) {
    int cycle = a.integer("--cycle", 1);
    int n_games = a.integer("--n-games", 100);
    int n_threads = a.integer("--n-threads", static_cast<int>(std::thread::hardware_concurrency()));
    if (n_threads < 1) n_threads = 1;
    std::string out_dir = a.str("--out-dir", ".");
    uint64_t base_seed = a.u64("--base-seed", 42);
    std::string backend = a.str("--backend", "heuristic");
    // Optional PGN export of the games played. OFF by default: training
    // consumes the .npz, so the PGNs are only for inspecting what the engine
    // actually plays — useful at a few hundred games, heavy at 1000/cycle.
    bool save_pgn = a.boolean("--save-pgn", false);
    const std::string pgn_date = pgn::today_yyyy_mm_dd();

    SelfPlayWorker::PlayConfig play_cfg;
    play_cfg.mcts_cfg = parse_search_config(a, "");
    play_cfg.use_mcts = a.boolean("--use-mcts", true);
    play_cfg.max_plies = a.integer("--max-plies", 200);
    play_cfg.open_policy_plies = a.integer("--open-policy-plies", 8);
    play_cfg.use_opening_book = a.boolean("--use-opening-book", true);
    play_cfg.book_plies = a.integer("--book-plies", 12);
    play_cfg.book_prob = a.real("--book-prob", 0.6f);
    play_cfg.quickdraw_halfmoves = a.integer("--quickdraw-halfmoves", 120);
    play_cfg.resign_enable = a.boolean("--resign-enable", false);
    play_cfg.resign_after_plies = a.integer("--resign-after-plies", 24);
    play_cfg.resign_value = a.real("--resign-value", -0.90f);
    play_cfg.resign_consec_ply = a.integer("--resign-consec-ply", 8);
    play_cfg.draw_penalty = a.real("--draw-penalty", 0.12f);
    play_cfg.policy_smooth_eps = a.real("--policy-smooth-eps", 0.03f);
    play_cfg.policy_eps = a.real("--policy-eps", 0.01f);
    play_cfg.max_samples_per_game = a.integer("--max-samples-per-game", 180);
    play_cfg.skip_late_shuffle_threshold = a.integer("--skip-late-shuffle-threshold", 70);

    // Syzygy tablebases (endgame adjudication <= N pieces). Loaded ONCE
    // here, before launching the threads (tb_init isn't thread-safe; probes
    // are). Without WITH_SYZYGY or without --syzygy-path, init() returns
    // false and use_syzygy stays off: identical behavior to before.
    std::string syzygy_path = a.str("--syzygy-path", "");
    if (!syzygy_path.empty()) {
        if (syzygy::init(syzygy_path)) {
            play_cfg.use_syzygy = true;
            // PART 2: DTZ policy rescoring (records endgame samples with
            // perfect policy). Requires the DTZ tables; off by default.
            play_cfg.syzygy_rescore = a.boolean("--syzygy-rescore", false);
            play_cfg.syzygy_rescore_plies = a.integer("--syzygy-rescore-plies", 8);
            std::printf("[selfplay_engine] Syzygy: tables loaded from '%s' (max %d pieces)%s\n",
                        syzygy_path.c_str(), syzygy::max_pieces(),
                        play_cfg.syzygy_rescore ? " [DTZ rescoring ON]" : "");
        } else {
            std::fprintf(stderr, "[selfplay_engine] Syzygy: no table loaded from '%s' "
                                  "(binary without WITH_SYZYGY or empty/wrong path) — adjudication OFF.\n",
                         syzygy_path.c_str());
        }
    }

    std::unique_ptr<InferenceEngine> engine;
    if (backend == "libtorch") {
        std::string weights_jit = a.str("--weights-jit", "");
        std::string device = a.str("--device", "cpu");
        bool fp16 = a.boolean("--fp16", true);
        int max_batch = a.integer("--max-batch", 8192);
        int flush_us = a.integer("--flush-us", 1000);
        engine = std::make_unique<InferenceEngine>(make_backend(backend, weights_jit, device, fp16), max_batch, flush_us);
        engine->start();
    }
    EvaluatorFactory factory{backend, cycle, engine.get(), play_cfg.mcts_cfg.leaf_batch_size};

    std::filesystem::create_directories(out_dir);

    std::atomic<int> next_game{1};
    std::atomic<int> games_done{0};
    std::atomic<long long> total_samples{0};
    // term_unknown counts games that ended with Termination::None, i.e. via a
    // defensive break in the game loop — it should stay at 0, and a non-zero
    // value is worth investigating (see the note on Termination).
    std::atomic<int> term_checkmate{0}, term_stalemate{0}, term_threefold{0}, term_fiftymove{0},
        term_resign{0}, term_quickdraw{0}, term_tablebase{0}, term_plylimit{0}, term_unknown{0};

    auto worker_fn = [&](int thread_idx) {
        auto evaluator = factory.make();
        SelfPlayWorker worker(*evaluator, base_seed + static_cast<uint64_t>(thread_idx) * 7919ULL);

        dataset_writer::GameArrays chunk;
        std::string pgn_text;  // accumulated only if --save-pgn
        // FIXED INEFFICIENCY: chunk.X/Z/PF/PD used to grow via repeated
        // insert() on every game without an initial reserve(), causing
        // repeated reallocate-and-copy of the entire already-accumulated
        // buffer (PD is the dominant field, 64*64 floats per sample).
        // Conservative per-thread estimate: games assigned to this thread
        // (n_games/n_threads rounded up) times the max samples-per-game cap
        // — can overestimate if games end with fewer samples than the cap,
        // but an excess reserve() is harmless while an underestimate
        // defeats the optimization.
        {
            long long est_games = (static_cast<long long>(n_games) + n_threads - 1) / n_threads;
            long long est_samples = est_games * play_cfg.max_samples_per_game;
            chunk.X.reserve(static_cast<size_t>(est_samples) * feature::FEATURE_SIZE);
            chunk.Z.reserve(static_cast<size_t>(est_samples));
            chunk.PF.reserve(static_cast<size_t>(est_samples) * 64);
            chunk.PD.reserve(static_cast<size_t>(est_samples) * 64 * 64);
            chunk.M.reserve(static_cast<size_t>(est_samples));
        }

        while (true) {
            int g = next_game.fetch_add(1);
            if (g > n_games) break;

            uint64_t game_seed = base_seed + static_cast<uint64_t>(g) * 1000003ULL;
            auto outcome = worker.play_one_game(play_cfg, game_seed);

            chunk.n += outcome.arrays.n;
            chunk.X.insert(chunk.X.end(), outcome.arrays.X.begin(), outcome.arrays.X.end());
            chunk.Z.insert(chunk.Z.end(), outcome.arrays.Z.begin(), outcome.arrays.Z.end());
            chunk.PF.insert(chunk.PF.end(), outcome.arrays.PF.begin(), outcome.arrays.PF.end());
            chunk.PD.insert(chunk.PD.end(), outcome.arrays.PD.begin(), outcome.arrays.PD.end());
            chunk.M.insert(chunk.M.end(), outcome.arrays.M.begin(), outcome.arrays.M.end());

            total_samples += outcome.arrays.n;
            games_done++;

            using T = game_rules::Termination;
            switch (outcome.termination) {
                case T::Checkmate: term_checkmate++; break;
                case T::Stalemate: term_stalemate++; break;
                case T::Threefold: term_threefold++; break;
                case T::FiftyMove: term_fiftymove++; break;
                case T::Resign: term_resign++; break;
                case T::Quickdraw: term_quickdraw++; break;
                case T::Tablebase: term_tablebase++; break;
                case T::PlyLimit: term_plylimit++; break;
                default: term_unknown++; break;
            }

            if (save_pgn) {
                auto tr = pgn::map_termination_and_result(outcome.termination, outcome.winner);
                pgn_text += pgn::build_pgn(outcome.moves, "explore", g, tr.termination, tr.result_str, pgn_date);
                pgn_text += "\n";
            }
        }

        if (chunk.n > 0) {
            std::string path = out_dir + "/dataset_explore_thread" + std::to_string(thread_idx) + "_c" +
                                std::to_string(cycle) + ".npz";
            dataset_writer::save_npz_atomic(path, chunk);
        }
        if (!pgn_text.empty()) {
            std::string path = out_dir + "/games_explore_thread" + std::to_string(thread_idx) + "_c" +
                                std::to_string(cycle) + ".pgn";
            std::ofstream f(path);
            if (f) f << pgn_text;
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; t++) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();

    if (engine) engine->stop();
    if (play_cfg.use_syzygy) syzygy::shutdown();

    std::printf(
        "[selfplay_engine] EXPLORE cycle=%d games=%d samples=%lld "
        "(checkmate=%d stalemate=%d threefold_rep=%d 50move=%d resign=%d quickdraw=%d tablebase=%d "
        "ply_limit=%d unknown=%d)\n",
        cycle, games_done.load(), total_samples.load(), term_checkmate.load(), term_stalemate.load(),
        term_threefold.load(), term_fiftymove.load(), term_resign.load(), term_quickdraw.load(),
        term_tablebase.load(), term_plylimit.load(), term_unknown.load());
}

// ---------------------------------------------------------------------------
// ARENA mode
// ---------------------------------------------------------------------------
void run_arena(const Args& a) {
    int cycle = a.integer("--cycle", 1);
    int n_games = a.integer("--n-games", 96);
    int n_threads = a.integer("--n-threads", static_cast<int>(std::thread::hardware_concurrency()));
    if (n_threads < 1) n_threads = 1;
    uint64_t base_seed = a.u64("--base-seed", 42);
    std::string backend = a.str("--backend", "heuristic");
    std::string sprt_out = a.str("--sprt-out", "arena_result.json");
    std::string out_dir = a.str("--out-dir", ".");
    bool save_pgn = a.boolean("--save-pgn", false);
    const std::string pgn_date = pgn::today_yyyy_mm_dd();

    // PER-SIDE backend (anchored evaluation): until now the arena
    // used a single --backend for both sides, so it could only play
    // candidate-vs-candidate (self-referential ELO) or two networks of the
    // same type. To measure ABSOLUTE strength, the candidate (--backend-a
    // libtorch) needs to play against a fixed-strength ANCHOR: the
    // fixed-cycle heuristic (--backend-b heuristic --cycle-b 1), a frozen
    // historical checkpoint (--backend-b libtorch --weights-jit-opponent
    // <historical>), or material. --backend-a/--backend-b fall back to
    // --backend if not passed, so pre-existing behavior stays identical.
    std::string backend_a = a.str("--backend-a", backend);
    std::string backend_b = a.str("--backend-b", backend);
    // PER-SIDE cycle: HeuristicEvaluator scales the tactical bonuses with
    // 0.85^(cycle-1), so the cycle DETERMINES its strength. A heuristic
    // anchor must use a FIXED cycle (typically 1) to stay stable and
    // comparable across the whole training curve; --cycle-b falls back to
    // --cycle if not passed.
    int cycle_a = cycle;
    int cycle_b = a.integer("--cycle-b", cycle);

    ArenaWorker::ArenaConfig arena_cfg;
    arena_cfg.cfg_a = parse_search_config(a, "");
    arena_cfg.cfg_b = parse_search_config(a, "opp-");
    arena_cfg.max_plies = a.integer("--max-plies", 200);
    arena_cfg.open_policy_plies = a.integer("--open-policy-plies", 6);
    arena_cfg.quickdraw_halfmoves = a.integer("--quickdraw-halfmoves", 100);
    arena_cfg.resign_enable = a.boolean("--resign-enable", true);
    arena_cfg.resign_after_plies = a.integer("--resign-after-plies", 24);
    arena_cfg.resign_value = a.real("--resign-value", -0.90f);
    arena_cfg.resign_consec_ply = a.integer("--resign-consec-ply", 8);

    // Syzygy tablebases (endgame adjudication <= N pieces), as in explore.
    // Loaded once before the threads. Also useful for anchor eval: exact
    // endgames + shorter games. Empty/without WITH_SYZYGY -> OFF.
    std::string syzygy_path = a.str("--syzygy-path", "");
    if (!syzygy_path.empty()) {
        if (syzygy::init(syzygy_path)) {
            arena_cfg.use_syzygy = true;
            std::printf("[selfplay_engine] Syzygy: tables loaded from '%s' (max %d pieces)\n",
                        syzygy_path.c_str(), syzygy::max_pieces());
        } else {
            std::fprintf(stderr, "[selfplay_engine] Syzygy: no table loaded from '%s' "
                                  "(binary without WITH_SYZYGY or empty/wrong path) — adjudication OFF.\n",
                         syzygy_path.c_str());
        }
    }

    // Device/fp16/batch are shared between the two sides (same GPU): only
    // "libtorch" sides create an InferenceEngine; heuristic/material don't
    // need one. Each libtorch side has its own engine (potentially
    // different weights: candidate vs anchor-checkpoint).
    std::string device = a.str("--device", "cpu");
    bool fp16 = a.boolean("--fp16", true);
    int max_batch = a.integer("--max-batch", 8192);
    int flush_us = a.integer("--flush-us", 1000);

    std::unique_ptr<InferenceEngine> engine_a, engine_b;
    if (backend_a == "libtorch") {
        std::string weights_a = a.str("--weights-jit", "");
        engine_a = std::make_unique<InferenceEngine>(make_backend("libtorch", weights_a, device, fp16), max_batch, flush_us);
        engine_a->start();
    }
    if (backend_b == "libtorch") {
        std::string weights_b = a.str("--weights-jit-opponent", "");
        engine_b = std::make_unique<InferenceEngine>(make_backend("libtorch", weights_b, device, fp16), max_batch, flush_us);
        engine_b->start();
    }
    EvaluatorFactory factory_a{backend_a, cycle_a, engine_a.get(), arena_cfg.cfg_a.leaf_batch_size};
    EvaluatorFactory factory_b{backend_b, cycle_b, engine_b.get(), arena_cfg.cfg_b.leaf_batch_size};

    if (save_pgn) std::filesystem::create_directories(out_dir);

    std::atomic<int> next_game{1};
    std::atomic<int> wins_a{0}, wins_b{0}, draws{0}, tb_adj{0};

    auto worker_fn = [&](int thread_idx) {
        auto eval_a = factory_a.make();
        auto eval_b = factory_b.make();
        ArenaWorker worker(*eval_a, *eval_b, base_seed + static_cast<uint64_t>(thread_idx) * 7919ULL);
        std::string pgn_text;  // accumulated only if --save-pgn

        while (true) {
            int g = next_game.fetch_add(1);
            if (g > n_games) break;

            ArenaWorker::ArenaConfig game_cfg = arena_cfg;
            game_cfg.a_plays_white = (g % 2 == 1);  // alternates colors between games

            uint64_t game_seed = base_seed + static_cast<uint64_t>(g) * 1000003ULL;
            auto outcome = worker.play_one_game(game_cfg, game_seed);

            if (outcome.result > 0) wins_a++;
            else if (outcome.result < 0) wins_b++;
            else draws++;
            if (outcome.termination == game_rules::Termination::Tablebase) tb_adj++;

            if (save_pgn) {
                // outcome.result is relative to A/B; the PGN [Result] tag is
                // relative to White/Black, so it is converted using the color
                // A played in THIS game.
                int winner = game_cfg.a_plays_white ? outcome.result : -outcome.result;
                auto tr = pgn::map_termination_and_result(outcome.termination, winner);
                pgn_text += pgn::build_pgn(outcome.moves, "arena", g, tr.termination, tr.result_str, pgn_date);
                pgn_text += "\n";
            }
        }

        if (!pgn_text.empty()) {
            std::string path = out_dir + "/games_arena_thread" + std::to_string(thread_idx) + "_c" +
                                std::to_string(cycle) + ".pgn";
            std::ofstream f(path);
            if (f) f << pgn_text;
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; t++) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();

    if (engine_a) engine_a->stop();
    if (engine_b) engine_b->stop();
    if (arena_cfg.use_syzygy) syzygy::shutdown();

    int wa = wins_a.load(), wb = wins_b.load(), d = draws.load(), tb = tb_adj.load();
    std::printf("[selfplay_engine] ARENA cycle=%d A[%s](wins)=%d B[%s](wins)=%d draws=%d (tablebase=%d)\n",
                cycle, backend_a.c_str(), wa, backend_b.c_str(), wb, d, tb);

    // JSON: besides wins/draws, includes the backends and PER-SIDE cycles,
    // so the anchored evaluation harness (evaluate_anchors.py) can record
    // exactly which anchor the game was played against.
    std::ofstream out(sprt_out);
    out << "{\n"
        << "  \"cycle\": " << cycle << ",\n"
        << "  \"wins_a\": " << wa << ",\n"
        << "  \"wins_b\": " << wb << ",\n"
        << "  \"draws\": " << d << ",\n"
        << "  \"backend_a\": \"" << backend_a << "\",\n"
        << "  \"backend_b\": \"" << backend_b << "\",\n"
        << "  \"cycle_a\": " << cycle_a << ",\n"
        << "  \"cycle_b\": " << cycle_b << "\n"
        << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    init_engine_tables();
    Args a(argc, argv);
    std::string mode = a.str("--mode", "explore");

    if (mode == "explore") {
        run_explore(a);
    } else if (mode == "arena") {
        run_arena(a);
    } else {
        std::fprintf(stderr, "[selfplay_engine] unknown --mode: %s (expected 'explore' or 'arena')\n", mode.c_str());
        return 1;
    }
    return 0;
}
