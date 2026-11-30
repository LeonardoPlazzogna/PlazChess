// "selfplay_engine" CLI executable: entry point of the C++ self-play
// pipeline. Invoked by the Python conductor once per phase per cycle
// (--mode explore / --mode arena; the other modes are below).
//
// SearchConfig's fields are command-line flags (--n-simulations, --c-puct,
// etc.), which the conductor writes.

#include "arena_worker.hpp"
#include "dataset_writer.hpp"
#include "engine_init.hpp"
#include "evaluator_material.hpp"
#include "finite_bits.hpp"
#include "heuristic_evaluator.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "mcts_search.hpp"
#include "pgn.hpp"
#include "opening_book.hpp"
#include "selfplay_worker.hpp"
#include "syzygy.hpp"
#include "uci_engine.hpp"
#include "uci_match.hpp"

#ifdef WITH_LIBTORCH
#include "libtorch_backend.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <csignal>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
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
    // strtol/strtod with explicit error checking (no character consumed, or
    // leftover non-numeric characters): a flag that's PRESENT but malformed
    // is an immediate fatal error, while an absent flag takes its default.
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
    // Leaves per InferenceEngine request in a batched search (see
    // mcts_search.cpp::choose_move).
    cfg.leaf_batch_size = a.integer("--" + prefix + "leaf-batch-size", 32);
    cfg.policy_temperature = a.real("--" + prefix + "policy-temperature", 1.0f);
    cfg.root_dirichlet_alpha = a.real("--" + prefix + "root-dirichlet-alpha", 0.0f);
    cfg.root_dirichlet_eps = a.real("--" + prefix + "root-dirichlet-eps", 0.25f);
    cfg.early_stop_enabled = a.boolean("--" + prefix + "early-stop-enabled", true);
    cfg.early_stop_check_every = a.integer("--" + prefix + "early-stop-check-every", 15);
    cfg.early_stop_min_visits = a.integer("--" + prefix + "early-stop-min-visits", 50);
    cfg.early_stop_best_ratio = a.real("--" + prefix + "early-stop-best-ratio", 0.75f);
    cfg.repeat_penalty_at_root = a.real("--" + prefix + "repeat-penalty-at-root", 0.15f);
    cfg.repetition_draw = a.boolean("--" + prefix + "repetition-draw", false);
    return cfg;
}

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------
std::unique_ptr<IModelBackend> make_backend(const std::string& backend, const std::string& weights_jit,
                                             const std::string& device, bool fp16) {
    if (backend == "libtorch") {
#ifdef WITH_LIBTORCH
        // A missing or wrong --weights-jit stops here with a readable message
        // and exit(1), like an unknown --backend/--mode, instead of an
        // uncaught c10::Error from torch::jit::load().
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

// --resign-source: "net" (a raw network evaluation after each move, the
// default) or "search" (the root value of the side's own search).
bool resign_source_is_search(const Args& a) {
    const std::string s = a.str("--resign-source", "net");
    if (s != "net" && s != "search") {
        std::fprintf(stderr, "[selfplay_engine] --resign-source must be net or search, not '%s'\n", s.c_str());
        std::exit(1);
    }
    return s == "search";
}

// Searches in which no child had a finite score (see mcts::best_child): should
// stay at 0, since non-finite network outputs are replaced.
void report_unscored_nodes() {
    if (const long long u = mcts::unscored_node_count(); u > 0)
        std::fprintf(stderr, "[selfplay_engine] WARNING: %lld times no child had a finite score "
                             "(the most visited one was taken)\n", u);
    if (const long long p = mcts::partly_unscored_node_count(); p > 0)
        std::fprintf(stderr, "[selfplay_engine] WARNING: %lld times some children had no finite score "
                             "(never chosen)\n", p);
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
    // parse_search_config).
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
    play_cfg.book_min_plies = a.integer("--book-min-plies", -1);
    // A book from a file instead of the built-in 23 lines (opening_book.hpp).
    const std::string book_file = a.str("--book-file", "");
    if (!book_file.empty()) {
        std::string err;
        size_t n_lines = opening_book::load_file(book_file, &err);
        if (n_lines == 0) {
            std::fprintf(stderr, "[selfplay_engine] --book-file: %s\n", err.c_str());
            std::exit(2);
        }
        std::printf("[selfplay_engine] opening book: %zu lines from %s\n", n_lines, book_file.c_str());
    }
    play_cfg.quickdraw_halfmoves = a.integer("--quickdraw-halfmoves", 120);
    play_cfg.resign_enable = a.boolean("--resign-enable", false);
    play_cfg.resign_after_plies = a.integer("--resign-after-plies", 24);
    play_cfg.resign_value = a.real("--resign-value", -0.90f);
    play_cfg.resign_consec_ply = a.integer("--resign-consec-ply", 8);
    play_cfg.resign_on_search = resign_source_is_search(a);
    play_cfg.resign_disable_prob = a.real("--resign-disable-prob", 0.0f);
    play_cfg.draw_penalty = a.real("--draw-penalty", 0.12f);
    play_cfg.policy_smooth_eps = a.real("--policy-smooth-eps", 0.03f);
    play_cfg.policy_eps = a.real("--policy-eps", 0.01f);
    play_cfg.max_samples_per_game = a.integer("--max-samples-per-game", 180);
    play_cfg.skip_late_shuffle_threshold = a.integer("--skip-late-shuffle-threshold", 70);
    play_cfg.temp_zero_after_ply = a.integer("--temp-zero-after-ply", 0);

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
    // Resignation calibration games (--resign-disable-prob): how many, how
    // many met the resign condition, and how many of those the side that
    // would have resigned did not actually lose.
    std::atomic<int> rc_games{0}, rc_would{0}, rc_false{0};
    // Book games, those that left their line before its end, and how many of
    // those rated the line's next move best (printed with --book-file or
    // --book-min-plies).
    std::atomic<int> book_games{0}, book_early{0}, book_theory{0};
    // Every side of every calibration game: (resign floor, 1 if it lost),
    // written to resign_floors_c<cycle>.txt for the conductor's adaptive
    // resignation threshold.
    std::mutex floors_mu;
    std::vector<std::pair<float, int>> floors;

    auto worker_fn = [&](int thread_idx) {
        auto evaluator = factory.make();
        SelfPlayWorker worker(*evaluator, base_seed + static_cast<uint64_t>(thread_idx) * 7919ULL);

        dataset_writer::GameArrays chunk;
        std::string pgn_text;  // accumulated only if --save-pgn
        // chunk.X/Z/PF/PD reserved once: the games assigned to this thread
        // (n_games/n_threads rounded up) times the max samples-per-game cap,
        // an upper bound.
        {
            long long est_games = (static_cast<long long>(n_games) + n_threads - 1) / n_threads;
            long long est_samples = est_games * play_cfg.max_samples_per_game;
            chunk.X.reserve(static_cast<size_t>(est_samples) * feature::FEATURE_SIZE);
            chunk.Z.reserve(static_cast<size_t>(est_samples));
            chunk.PF.reserve(static_cast<size_t>(est_samples) * 64);
            chunk.PD.reserve(static_cast<size_t>(est_samples) * 64 * 64);
            chunk.M.reserve(static_cast<size_t>(est_samples));
            if (movegen::underpromotion()) chunk.PP.reserve(static_cast<size_t>(est_samples) * PROMO_HEAD_SIZE);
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
            chunk.Q.insert(chunk.Q.end(), outcome.arrays.Q.begin(), outcome.arrays.Q.end());
            chunk.PP.insert(chunk.PP.end(), outcome.arrays.PP.begin(), outcome.arrays.PP.end());  // empty if off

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
            if (outcome.book_exit >= 0) {
                book_games++;
                if (outcome.book_left_early) {
                    book_early++;
                    if (outcome.book_theory_top) book_theory++;
                }
            }
            if (outcome.resign_check) {
                rc_games++;
                if (outcome.would_resign != 0) {
                    rc_would++;
                    if (outcome.winner != -outcome.would_resign) rc_false++;
                }
                std::lock_guard<std::mutex> lk(floors_mu);
                for (int s = 0; s < 2; s++)
                    if (finite_bits(outcome.resign_floor[s]))  // not std::isfinite: see finite_bits.hpp
                        floors.emplace_back(outcome.resign_floor[s], outcome.winner == (s == 0 ? -1 : 1) ? 1 : 0);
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
    report_unscored_nodes();
    if (play_cfg.use_syzygy) syzygy::shutdown();

    std::printf(
        "[selfplay_engine] EXPLORE cycle=%d games=%d samples=%lld "
        "(checkmate=%d stalemate=%d threefold_rep=%d 50move=%d resign=%d quickdraw=%d tablebase=%d "
        "ply_limit=%d unknown=%d)\n",
        cycle, games_done.load(), total_samples.load(), term_checkmate.load(), term_stalemate.load(),
        term_threefold.load(), term_fiftymove.load(), term_resign.load(), term_quickdraw.load(),
        term_tablebase.load(), term_plylimit.load(), term_unknown.load());
    if (!book_file.empty() || play_cfg.book_min_plies >= 0)
        std::printf("[selfplay_engine] BOOK cycle=%d book_games=%d left_early=%d theory_top=%d\n", cycle,
                    book_games.load(), book_early.load(), book_theory.load());
    if (play_cfg.resign_enable && play_cfg.resign_disable_prob > 0.0f) {
        std::printf("[selfplay_engine] RESIGN-CHECK cycle=%d games=%d would_resign=%d false_resign=%d\n",
                    cycle, rc_games.load(), rc_would.load(), rc_false.load());
        std::string path = out_dir + "/resign_floors_c" + std::to_string(cycle) + ".txt";
        std::ofstream f(path);
        f << "# resign_floor lost (one line per side of each calibration game)\n";
        for (const auto& [v, lost] : floors) f << v << ' ' << lost << '\n';
        std::printf("[selfplay_engine] RESIGN-FLOORS cycle=%d sides=%zu file=%s\n", cycle, floors.size(), path.c_str());
    }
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

    // PER-SIDE backend (anchored evaluation): the candidate (--backend-a
    // libtorch) can play a fixed-strength ANCHOR: the fixed-cycle heuristic
    // (--backend-b heuristic --cycle-b 1), a frozen checkpoint (--backend-b
    // libtorch --weights-jit-opponent <checkpoint>), or material.
    // --backend-a/--backend-b fall back to --backend if not passed.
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
    arena_cfg.resign_on_search = resign_source_is_search(a);
    arena_cfg.reuse_trees = a.boolean("--arena-reuse-tree", false);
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
        engine_a->set_label("A");
        engine_a->start();
    }
    if (backend_b == "libtorch") {
        std::string weights_b = a.str("--weights-jit-opponent", "");
        engine_b = std::make_unique<InferenceEngine>(make_backend("libtorch", weights_b, device, fp16), max_batch, flush_us);
        engine_b->set_label("B");
        engine_b->start();
    }
    EvaluatorFactory factory_a{backend_a, cycle_a, engine_a.get(), arena_cfg.cfg_a.leaf_batch_size};
    EvaluatorFactory factory_b{backend_b, cycle_b, engine_b.get(), arena_cfg.cfg_b.leaf_batch_size};

    if (save_pgn) std::filesystem::create_directories(out_dir);

    std::atomic<int> next_game{1};
    std::atomic<int> wins_a{0}, wins_b{0}, draws{0}, tb_adj{0};
    std::atomic<long long> reused_visits{0};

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
            reused_visits += outcome.reused_visits;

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
    report_unscored_nodes();
    if (arena_cfg.use_syzygy) syzygy::shutdown();

    int wa = wins_a.load(), wb = wins_b.load(), d = draws.load(), tb = tb_adj.load();
    if (arena_cfg.reuse_trees)
        std::printf("[selfplay_engine] ARENA tree reuse: %lld root visits carried over\n", reused_visits.load());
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


// ---------------------------------------------------------------------------
// Crash backtrace
// ---------------------------------------------------------------------------
// On a fatal signal the engine prints the stack of the crashing thread to
// stderr, which the conductor logs, then re-raises the signal so the exit
// status stays the same. The "+0x..." offsets resolve with:
// addr2line -f -C -e selfplay_engine <offset>.
#if defined(__linux__) || defined(__APPLE__)
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
namespace {
extern "C" void crash_handler(int sig) {
    static const char msg[] = "\n[selfplay_engine] FATAL signal, backtrace of the crashing thread:\n";
    ssize_t ignored = write(STDERR_FILENO, msg, sizeof msg - 1);
    (void)ignored;
    void* frames[64];
    int n = backtrace(frames, 64);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
void install_crash_handler() {
    void* warm[1];
    backtrace(warm, 1);  // loads libgcc now: the first call may allocate, not safe inside the handler
    for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) std::signal(s, crash_handler);
}
}  // namespace
#else
namespace {
void install_crash_handler() {}
}  // namespace
#endif

// ---------------------------------------------------------------------------
// UCI-MATCH mode: the network against a UCI engine (Stockfish at a set
// strength), the long run's external scale. --n-games games, an even number:
// each opening twice with the colors swapped. The openings are the book's
// lines (built-in or --book-file) cut at --book-plies plies, shuffled with
// --base-seed: the same seed gives the same openings at every checkpoint.
// --n-threads games at a time, each thread with its own engine process; the
// network's evaluations share one InferenceEngine, as in the arena. Stockfish
// thinks for a fixed number of nodes (--uci-go "nodes N"), not a time, so its
// strength does not depend on how busy the CPU is.
// ---------------------------------------------------------------------------
void run_uci_match(const Args& a) {
    std::signal(SIGPIPE, SIG_IGN);  // a dead engine fails its game, not the match
    int n_games = a.integer("--n-games", 100);
    n_games += n_games % 2;
    int n_threads = a.integer("--n-threads", 16);
    if (n_threads < 1) n_threads = 1;
    const uint64_t base_seed = a.u64("--base-seed", 42);
    const std::string backend = a.str("--backend", "libtorch");
    const std::string engine_path = a.str("--uci-engine", "");
    const std::string options_text = a.str("--uci-options", "");  // "Threads=1;UCI_LimitStrength=true;UCI_Elo=1700"
    const std::string result_out = a.str("--result-out", "uci_match_result.json");
    const std::string label = a.str("--label", "uci-match");
    const std::string out_dir = a.str("--out-dir", ".");
    const bool save_pgn = a.boolean("--save-pgn", false);
    const std::string pgn_date = pgn::today_yyyy_mm_dd();
    if (engine_path.empty()) {
        std::fprintf(stderr, "[selfplay_engine] --uci-engine is required in uci-match mode\n");
        std::exit(2);
    }

    UciMatchWorker::Config cfg;
    cfg.search = parse_search_config(a, "");
    cfg.go_args = a.str("--uci-go", "nodes 150000");
    cfg.max_plies = a.integer("--max-plies", 300);

    std::vector<std::pair<std::string, std::string>> options;
    {
        std::stringstream ss(options_text);
        std::string item;
        while (std::getline(ss, item, ';')) {
            auto eq = item.find('=');
            if (eq == std::string::npos || eq == 0) continue;
            options.emplace_back(item.substr(0, eq), item.substr(eq + 1));
        }
    }

    const std::string syzygy_path = a.str("--syzygy-path", "");
    if (!syzygy_path.empty() && syzygy::init(syzygy_path)) cfg.use_syzygy = true;

    const std::string book_file = a.str("--book-file", "");
    if (!book_file.empty()) {
        std::string err;
        if (opening_book::load_file(book_file, &err) == 0) {
            std::fprintf(stderr, "[selfplay_engine] --book-file: %s\n", err.c_str());
            std::exit(2);
        }
    }
    const int book_plies = a.integer("--book-plies", 8);
    std::vector<std::vector<Move>> openings;
    {
        std::set<std::string> seen;
        for (const auto& line : opening_book::lines()) {
            if (static_cast<int>(line.size()) < book_plies) continue;
            std::vector<Move> cut(line.begin(), line.begin() + book_plies);
            std::string key;
            for (const Move& m : cut) key += opening_book::to_uci(m);
            if (seen.insert(key).second) openings.push_back(std::move(cut));
        }
        if (openings.empty()) openings.push_back({});  // no line long enough: the starting position
        std::mt19937_64 rng(base_seed);
        std::shuffle(openings.begin(), openings.end(), rng);
    }

    const std::string device = a.str("--device", "cuda");
    const bool fp16 = a.boolean("--fp16", true);
    std::unique_ptr<InferenceEngine> engine;
    if (backend == "libtorch") {
        engine = std::make_unique<InferenceEngine>(make_backend("libtorch", a.str("--weights-jit", ""), device, fp16),
                                                   a.integer("--max-batch", 8192), a.integer("--flush-us", 1000));
        engine->set_label("net");
        engine->start();
    }
    EvaluatorFactory factory{backend, a.integer("--cycle", 1), engine.get(), cfg.search.leaf_batch_size};
    if (save_pgn) std::filesystem::create_directories(out_dir);

    std::atomic<int> next_game{0};
    std::atomic<int> errors{0}, underpromotions{0};
    std::mutex mu;
    int wdl[2][3] = {{0, 0, 0}, {0, 0, 0}};  // [network White/Black][win, draw, loss]
    std::map<std::string, int> terminations;
    std::string first_error;

    auto worker_fn = [&](int thread_idx) {
        auto evaluator = factory.make();
        UciEngine uci;
        std::string err;
        if (!uci.start(engine_path, options, &err)) {
            std::lock_guard<std::mutex> lk(mu);
            if (first_error.empty()) first_error = err;
            errors++;
            return;
        }
        UciMatchWorker worker(*evaluator, uci, base_seed + static_cast<uint64_t>(thread_idx) * 7919ULL);
        std::string pgn_text;
        while (true) {
            const int g = next_game.fetch_add(1);
            if (g >= n_games) break;
            const bool net_white = g % 2 == 0;
            const auto& opening = openings[static_cast<size_t>(g / 2) % openings.size()];
            auto outcome = worker.play_one_game(cfg, opening, net_white);
            std::lock_guard<std::mutex> lk(mu);
            if (outcome.error) {
                errors++;
                if (first_error.empty()) first_error = outcome.error_text;
                continue;
            }
            wdl[net_white ? 0 : 1][outcome.result > 0 ? 0 : (outcome.result == 0 ? 1 : 2)]++;
            terminations[game_rules::termination_name(outcome.termination)]++;
            underpromotions += outcome.underpromotions;
            if (save_pgn) {
                const int winner = net_white ? outcome.result : -outcome.result;  // White/Black terms
                auto tr = pgn::map_termination_and_result(outcome.termination, winner);
                pgn_text += pgn::build_pgn(outcome.moves, label + (net_white ? " (network White)" : " (network Black)"),
                                           g + 1, tr.termination, tr.result_str, pgn_date);
                pgn_text += "\n";
            }
        }
        uci.stop();
        if (!pgn_text.empty()) {
            std::ofstream f(out_dir + "/games_uci_match_thread" + std::to_string(thread_idx) + ".pgn");
            if (f) f << pgn_text;
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; t++) pool.emplace_back(worker_fn, t);
    for (auto& th : pool) th.join();
    if (engine) engine->stop();
    report_unscored_nodes();
    if (cfg.use_syzygy) syzygy::shutdown();

    const int w = wdl[0][0] + wdl[1][0], d = wdl[0][1] + wdl[1][1], l = wdl[0][2] + wdl[1][2];
    std::printf("[selfplay_engine] UCI-MATCH %s network %d-%d-%d (as White %d-%d-%d, as Black %d-%d-%d) "
                "errors=%d underpromotions=%d openings=%zu\n",
                label.c_str(), w, d, l, wdl[0][0], wdl[0][1], wdl[0][2], wdl[1][0], wdl[1][1], wdl[1][2],
                errors.load(), underpromotions.load(), openings.size());
    if (!first_error.empty()) std::printf("[selfplay_engine] UCI-MATCH first error: %s\n", first_error.c_str());

    auto json_escape = [](const std::string& s) {
        std::string o;
        for (char c : s) {
            if (c == '"' || c == '\\') o += '\\';
            o += c;
        }
        return o;
    };
    std::ofstream out(result_out);
    out << "{\n"
        << "  \"label\": \"" << json_escape(label) << "\",\n"
        << "  \"uci_options\": \"" << json_escape(options_text) << "\",\n"
        << "  \"uci_go\": \"" << json_escape(cfg.go_args) << "\",\n"
        << "  \"wins\": " << w << ",\n"
        << "  \"draws\": " << d << ",\n"
        << "  \"losses\": " << l << ",\n"
        << "  \"white\": [" << wdl[0][0] << ", " << wdl[0][1] << ", " << wdl[0][2] << "],\n"
        << "  \"black\": [" << wdl[1][0] << ", " << wdl[1][1] << ", " << wdl[1][2] << "],\n"
        << "  \"errors\": " << errors.load() << ",\n"
        << "  \"underpromotions\": " << underpromotions.load() << ",\n"
        << "  \"terminations\": {";
    bool first = true;
    for (const auto& [name, count] : terminations) {
        out << (first ? "" : ", ") << "\"" << name << "\": " << count;
        first = false;
    }
    out << "}\n}\n";
}

// ---------------------------------------------------------------------------
// UCI mode (--mode uci): the network with its search as a UCI engine on
// stdin/stdout, to play against it from a GUI or from a play page. The
// search comes from the usual flags; "go nodes N" sets the simulations of
// one search, the option Simulations those of every search. The tree follows
// the game: the engine plays its own move into the game it knows, so when
// the next "position" extends that game only the new moves are applied and
// the subtree is reused; any other position (a takeback, a new game) starts
// over. Before "bestmove" an "info" line gives the search's value for the
// side to move, as centipawns and as Q in [-1, 1]. Only "position startpos"
// is supported; promotions to every piece with --underpromotion, only to a
// queen without it.
// ---------------------------------------------------------------------------
void run_uci(const Args& a) {
    const std::string backend = a.str("--backend", "libtorch");
    SearchConfig search = parse_search_config(a, "");
    std::unique_ptr<InferenceEngine> engine;
    if (backend == "libtorch") {
        engine = std::make_unique<InferenceEngine>(
            make_backend("libtorch", a.str("--weights-jit", ""), a.str("--device", "cuda"), a.boolean("--fp16", true)),
            a.integer("--max-batch", 8192), a.integer("--flush-us", 1000));
        engine->set_label("net");
        engine->start();
    }
    EvaluatorFactory factory{backend, a.integer("--cycle", 1), engine.get(), search.leaf_batch_size};
    auto evaluator = factory.make();
    MctsTree tree(a.u64("--base-seed", 42));
    game_rules::GameState game;
    std::vector<std::string> known;  // the game's moves, the engine's own included
    auto restart = [&]() {
        game.reset();
        tree.reset_for_new_game();
        known.clear();
    };
    auto say = [](const std::string& s) { std::cout << s << std::endl; };
    restart();

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") {
            say("id name PlazChess");
            say("id author Leonardo Plazzogna");
            say("option name Simulations type spin default " + std::to_string(search.n_simulations) +
                " min 1 max 100000");
            say("uciok");
        } else if (cmd == "isready") {
            say("readyok");
        } else if (cmd == "ucinewgame") {
            restart();
        } else if (cmd == "setoption") {
            std::string w, name, value;
            in >> w;  // "name"
            while (in >> w && w != "value") name += (name.empty() ? "" : " ") + w;
            in >> value;
            if (name == "Simulations" && std::atoi(value.c_str()) > 0) search.n_simulations = std::atoi(value.c_str());
        } else if (cmd == "position") {
            std::string w;
            in >> w;
            if (w != "startpos") {
                say("info string only 'position startpos [moves ...]' is supported: back to the start");
                restart();
                continue;
            }
            std::vector<std::string> moves;
            if (in >> w && w == "moves")
                while (in >> w) moves.push_back(w);
            const bool extends =
                moves.size() >= known.size() && std::equal(known.begin(), known.end(), moves.begin());
            if (!extends) restart();
            for (size_t i = known.size(); i < moves.size(); i++) {
                Move mv;
                const std::string& s = moves[i];
                if (!UciMatchWorker::parse_uci_move(s, &mv) || !UciMatchWorker::is_legal(game.position(), mv) ||
                    (!movegen::underpromotion() && s.size() >= 5 && s[4] != 'q')) {
                    say("info string illegal or unsupported move " + s + ": back to the start");
                    restart();
                    break;
                }
                tree.advance_root(mv);
                game.step(mv);
                known.push_back(s);
            }
        } else if (cmd == "go") {
            SearchConfig cfg = search;
            std::string w;
            while (in >> w) {
                int n = 0;
                if (w == "nodes" && in >> n && n > 0) cfg.n_simulations = n;
            }
            ChessPosition& pos = game.position();
            if (pos.done()) {
                say("bestmove 0000");
                continue;
            }
            auto r = mcts::choose_move(tree, pos, *evaluator, cfg, /*explore=*/false, &game.position_counts());
            const std::string best = UciMatchWorker::uci_text(pos, r.move);
            const float q = (r.search_q >= -1.0f && r.search_q <= 1.0f) ? r.search_q : r.root_value;
            const double p = std::min(0.999, std::max(0.001, (q + 1.0) / 2.0));
            const int cp = static_cast<int>(std::lround(400.0 * std::log10(p / (1.0 - p))));
            char qtext[32];
            std::snprintf(qtext, sizeof(qtext), "%.4f", q);
            say("info depth 1 score cp " + std::to_string(cp) + " string q " + qtext);
            say("bestmove " + best);
            game.step(r.move);  // choose_move already moved the tree's root to it
            known.push_back(best);
        } else if (cmd == "quit") {
            break;
        }
        // "stop", "ponderhit" and the rest: nothing to do, searches are synchronous
    }
    if (engine) engine->stop();
}

int main(int argc, char** argv) {
    install_crash_handler();
    init_engine_tables();
    Args a(argc, argv);
    // Underpromotions as moves of their own (off: every promotion is a queen)
    movegen::set_underpromotion(a.boolean("--underpromotion", false));
    std::string mode = a.str("--mode", "explore");

    if (mode == "explore") {
        run_explore(a);
    } else if (mode == "arena") {
        run_arena(a);
    } else if (mode == "uci-match") {
        run_uci_match(a);
    } else if (mode == "uci") {
        run_uci(a);
    } else {
        std::fprintf(stderr, "[selfplay_engine] unknown --mode: %s (expected 'explore', 'arena', 'uci-match' or 'uci')\n",
                     mode.c_str());
        return 1;
    }
    return 0;
}
