// PlazChess as a UCI engine for chess programs (En Croissant, Cute Chess,
// Arena...): LR1's network on ONNX Runtime, with the engine's own search, the
// one of the Stockfish ladder (engine_cpp; SearchConfig's between_waves hook
// is set here). It extends the engine's
// --mode uci (engine_cpp/src/main.cpp, run_uci) with what a program expects:
//
//   - "position fen ..." as well as "position startpos", with moves after it.
//     The network reads the seven positions before the current one, so a
//     position given by FEN, without the moves that led to it, is judged with
//     less information: an "info string" says so;
//   - time control: "go wtime/btime/winc/binc/movestogo" and "go movetime"
//     become a number of simulations, from the speed measured on this
//     computer, with a hard time limit as well; "go nodes N" sets the
//     simulations; "go infinite" searches until "stop";
//   - the search runs in its own thread, so "isready" is answered at once;
//     between waves of simulations (about a third of a second on a laptop)
//     it reports its line once a second and ends on "stop", "quit" or the
//     time limit;
//   - options Simulations, Threads, MoveOverhead and Network.
//
// Like run_uci, the tree follows the game: when the next "position" extends
// the game the engine knows with the engine's own move, the subtree is
// reused. The position stays the one the program gave until it gives
// another: a second "go" searches the same position again.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "chess_position.hpp"
#include "engine_init.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "mcts_search.hpp"
#include "mcts_tree.hpp"
#include "movegen.hpp"
#include "onnx_backend.hpp"
#include "opening_book.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

// The network's version, from uci/VERSION through the build scripts
// (-DPLAZ_NET=...): the engine's name and the network's file name.
#ifndef PLAZ_NET
#define PLAZ_NET "c1000"
#endif
const char* const ENGINE_NAME = "PlazChess LR1-" PLAZ_NET;
const char* const DEFAULT_NETWORK = "plazchess-lr1-" PLAZ_NET ".onnx";

// "go infinite": simulations until "stop", within the tree's node pool
// (MctsTree::POOL_SIZE, a million); about an hour and a half on a laptop,
// then it waits for "stop"
constexpr int INFINITE_SIMULATIONS = 500'000;

std::mutex out_mutex;
void say(const std::string& s) {
    std::lock_guard<std::mutex> lk(out_mutex);
    std::cout << s << std::endl;
}

// The folder of this executable: the network is looked for there first.
std::filesystem::path exe_dir(const char* argv0) {
#ifdef _WIN32
    // room for long paths (beyond MAX_PATH, 260): a folder deep in a profile
    std::vector<wchar_t> buf(32768);
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n > 0 && n < buf.size()) return std::filesystem::path(std::wstring(buf.data(), n)).parent_path();
#else
    std::error_code ec_self;
    auto self = std::filesystem::read_symlink("/proc/self/exe", ec_self);
    if (!ec_self) return self.parent_path();
#endif
    std::error_code ec;
    auto p = std::filesystem::canonical(argv0, ec);
    return ec ? std::filesystem::current_path() : p.parent_path();
}

// The search of the Stockfish ladder and of the site's play page: main.cpp's
// parse_search_config defaults with the ladder's flags (stockfish_ladder.py).
SearchConfig ladder_config() {
    SearchConfig c;
    c.n_simulations = 600;
    c.c_puct = 1.0f;
    c.max_depth = 64;
    c.pw_c = 1.0f;
    c.pw_alpha = 0.5f;
    c.leaf_batch_size = 32;
    c.policy_temperature = 0.0f;
    c.root_dirichlet_alpha = 0.0f;
    c.root_dirichlet_eps = 0.0f;
    c.early_stop_enabled = true;
    c.early_stop_check_every = 15;
    c.early_stop_min_visits = 50;
    c.early_stop_best_ratio = 0.75f;
    c.repeat_penalty_at_root = 0.15f;
    c.repetition_draw = true;
    // The two aids for won endgames, the UCI options MateSolver and
    // MovesLeft, on by default; the ladder searched without them.
    c.mate_solver = true;
    c.moves_left_slope = 0.0027f;
    c.moves_left_threshold = 0.8f;
    return c;
}

std::string uci_text(const ChessPosition& pos, const Move& m) {
    std::string s = opening_book::to_uci(m);
    auto board = pos.board();
    const int piece = board[m.fr][m.fc];
    if (std::abs(piece) == 1 && (m.tr == 7 || m.tr == 0)) s += "qrbn"[m.promo & 3];
    return s;
}

bool parse_move(const ChessPosition& pos, const std::string& s, Move* m) {
    if (s.size() < 4 || s[0] < 'a' || s[0] > 'h' || s[2] < 'a' || s[2] > 'h' || s[1] < '1' || s[1] > '8' ||
        s[3] < '1' || s[3] > '8')
        return false;
    m->fc = static_cast<int8_t>(s[0] - 'a');
    m->fr = static_cast<int8_t>(s[1] - '1');
    m->tc = static_cast<int8_t>(s[2] - 'a');
    m->tr = static_cast<int8_t>(s[3] - '1');
    m->promo = 0;
    if (s.size() >= 5) {
        const char* piece = std::strchr("qrbn", s[4]);
        if (piece == nullptr) return false;
        m->promo = static_cast<uint8_t>(piece - "qrbn");
    }
    auto legal = pos.legal_moves();
    const uint16_t idx = move_to_index(*m);
    for (int i = 0; i < legal.count; i++)
        if (legal.moves[i] == idx) return true;
    return false;
}

// The game the engine knows: where it started and the moves since, with the
// repetition counts the search's repetition rule reads (as GameState keeps them).
struct Game {
    std::string fen;  // empty: the starting position
    std::vector<std::string> moves;
    ChessPosition pos;
    std::unordered_map<uint64_t, int> counts;

    bool reset(const std::string& f, std::string* err) {
        pos.reset();
        if (!f.empty() && !pos.set_fen(f, err)) {
            pos.reset();
            fen.clear();
            moves.clear();
            counts.clear();
            counts[pos.zkey()] = 1;
            return false;
        }
        fen = f;
        moves.clear();
        counts.clear();
        counts[pos.zkey()] = 1;
        return true;
    }
    void step(const Move& m, const std::string& text) {
        pos.push(m);
        ++counts[pos.zkey()];
        moves.push_back(text);
    }
};

struct GoParams {
    long long wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1;
    int movestogo = 0, nodes = 0;
    bool infinite = false;
};

class Engine {
public:
    explicit Engine(std::filesystem::path dir) : dir_(std::move(dir)), cfg_(ladder_config()), tree_(42) {
        std::string err;
        tree_.reset_for_new_game();
        game_.reset("", &err);
    }
    ~Engine() {
        finish();
        if (infer_) infer_->stop();
    }

    void loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream in(line);
            std::string cmd;
            in >> cmd;
            if (cmd == "uci") {
                say(std::string("id name ") + ENGINE_NAME);
                say("id author Leonardo Plazzogna");
                say("option name Simulations type spin default 600 min 1 max 100000");
                say("option name Threads type spin default 0 min 0 max 256");
                say("option name MoveOverhead type spin default 100 min 0 max 5000");
                say(std::string("option name Network type string default ") + DEFAULT_NETWORK);
                // The two aids for won endgames (SearchConfig::mate_solver,
                // moves_left_slope), on by default
                say("option name MateSolver type check default true");
                say("option name MovesLeft type check default true");
                say("uciok");
            } else if (cmd == "isready") {
                if (!searching_) ensure_loaded();
                say("readyok");
            } else if (cmd == "setoption") {
                finish();
                set_option(in);
            } else if (cmd == "ucinewgame") {
                finish();
                restart("");
            } else if (cmd == "position") {
                finish();
                position(in);
            } else if (cmd == "go") {
                finish();
                go(in);
            } else if (cmd == "stop") {
                request_stop();
            } else if (cmd == "quit") {
                break;
            } else if (cmd == "bench") {
                finish();
                bench();
            }
            // "ponderhit", "debug", "register": nothing to do
        }
        finish();
    }

private:
    // --- options and loading -------------------------------------------------

    void set_option(std::istringstream& in) {
        std::string w, name, value;
        in >> w;  // "name"
        while (in >> w && w != "value") name += (name.empty() ? "" : " ") + w;
        std::getline(in, value);
        value.erase(0, value.find_first_not_of(' '));
        if (name == "Simulations") {
            const int n = std::atoi(value.c_str());
            if (n > 0) cfg_.n_simulations = n;
        } else if (name == "Threads") {
            const int n = std::max(0, std::atoi(value.c_str()));
            if (n != threads_) { threads_ = n; unload(); }
        } else if (name == "MoveOverhead") {
            overhead_ms_ = std::max(0, std::atoi(value.c_str()));
        } else if (name == "Network") {
            if (value != network_) { network_ = value; unload(); }
        } else if (name == "MateSolver") {
            cfg_.mate_solver = value == "true";
        } else if (name == "MovesLeft") {
            // Lc0's default slope: the size of the effect per ply; only where
            // the game is decided, |Q| >= 0.8 (about 4 pawns in the score
            // reported)
            cfg_.moves_left_slope = value == "true" ? 0.0027f : 0.0f;
            cfg_.moves_left_threshold = 0.8f;
        }
    }

    std::filesystem::path network_path() const {
        std::filesystem::path p(network_);
        if (p.is_absolute()) return p;
        if (std::filesystem::exists(dir_ / p)) return dir_ / p;
        return p;
    }

    void unload() {
        evaluator_.reset();
        if (infer_) infer_->stop();
        infer_.reset();
        loaded_ = false;
    }

    bool ensure_loaded() {
        if (loaded_) return true;
        const auto path = network_path();
        if (!std::filesystem::exists(path)) {
            say("info string network not found: " + path.string());
            return false;
        }
        try {
            const auto t0 = std::chrono::steady_clock::now();
            auto backend = std::make_unique<OnnxBackend>(path.string(), threads_);
            // a window of 50 microseconds to group requests: the search sends
            // one position at a time (select_leaf evaluates each leaf as it
            // expands it), so there is nothing to wait for, and the engine
            // spins through the window; 1,000 cost about a millisecond per
            // evaluation
            infer_ = std::make_unique<InferenceEngine>(std::move(backend), 8192, 50);
            infer_->set_label("net");
            infer_->start();
            evaluator_ = std::make_unique<InferenceEngineEvaluator>(*infer_, cfg_.leaf_batch_size);
            loaded_ = true;
            // two short searches on a tree of their own: the first warms the
            // runtime up, the second measures this computer's speed. On
            // another position: on the same one the second search would find
            // the first one's evaluations and look twice as fast. Real
            // searches correct the estimate as the game goes on.
            MctsTree scratch(7);
            SearchConfig c = cfg_;
            c.n_simulations = 96;
            c.early_stop_enabled = false;
            auto timed = [&](const char* fen) {
                ChessPosition p;
                p.set_fen(fen);
                std::unordered_map<uint64_t, int> counts{{p.zkey(), 1}};
                scratch.reset_for_new_game();
                const auto a = std::chrono::steady_clock::now();
                auto r = mcts::choose_move(scratch, p, *evaluator_, c, false, &counts);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
                return s > 0 ? r.stats.nodes_visited / s : 0.0;
            };
            timed("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            const auto t1 = std::chrono::steady_clock::now();
            const double measured = timed("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
            if (measured > 0) nps_ = measured;
            const double load_s = std::chrono::duration<double>(t1 - t0).count();
            char buf[160];
            std::snprintf(buf, sizeof(buf), "info string network loaded in %.1f s, about %.0f simulations per second",
                          load_s, nps_);
            say(buf);
        } catch (const std::exception& e) {
            say(std::string("info string cannot load the network: ") + e.what());
            unload();
            return false;
        }
        return true;
    }

    // --- the game ------------------------------------------------------------

    void restart(const std::string& fen) {
        std::string err;
        tree_.reset_for_new_game();
        ahead_ = false;
        if (!game_.reset(fen, &err)) say("info string bad FEN (" + err + "): back to the start");
    }

    static bool same_move(const Move& a, const Move& b) {
        return a.fr == b.fr && a.fc == b.fc && a.tr == b.tr && a.tc == b.tc && a.promo == b.promo;
    }

    void position(std::istringstream& in) {
        std::string w, fen;
        in >> w;
        if (w == "fen") {
            std::vector<std::string> parts;
            while (in >> w && w != "moves") parts.push_back(w);
            for (size_t i = 0; i < parts.size(); i++) fen += (i ? " " : "") + parts[i];
        } else if (w == "startpos") {
            in >> w;  // "moves" or nothing
        } else {
            say("info string unknown position command: back to the start");
            restart("");
            return;
        }
        std::vector<std::string> moves;
        while (in >> w) moves.push_back(w);

        const bool same_start = fen == game_.fen;
        const bool extends = same_start && moves.size() >= game_.moves.size() &&
                             std::equal(game_.moves.begin(), game_.moves.end(), moves.begin());
        if (!extends) {
            restart(fen);
            if (!fen.empty())
                say("info string a position given by FEN has no history: the network reads the seven "
                    "positions before the current one, so it judges this one with less information");
        }
        for (size_t i = game_.moves.size(); i < moves.size(); i++) {
            Move mv;
            if (!parse_move(game_.pos, moves[i], &mv)) {
                say("info string illegal move " + moves[i] + ": the moves after it are ignored");
                break;
            }
            if (ahead_) {
                // the tree is already past the engine's own move: if this is
                // that move, the tree is where the game is; if not, it is lost
                ahead_ = false;
                if (same_move(mv, ahead_move_)) {
                    game_.step(mv, moves[i]);
                    continue;
                }
                tree_.reset_for_new_game();
            }
            tree_.advance_root(mv);
            game_.step(mv, moves[i]);
        }
    }

    // --- the search ----------------------------------------------------------

    // The time a move may take, in milliseconds: the planned share and the
    // hard limit, or -1 for both when the program gives no time. The plan
    // becomes simulations through the measured speed; the limit ends the
    // search even if the computer has slowed down meanwhile.
    struct Budget {
        double plan_ms = -1, limit_ms = -1;
    };
    Budget budget(const GoParams& g) const {
        Budget b;
        const bool white = game_.pos.current_player() == 1;
        const long long left = white ? g.wtime : g.btime;
        const long long inc = white ? g.winc : g.binc;
        if (g.movetime > 0) {
            b.plan_ms = b.limit_ms = std::max(1.0, static_cast<double>(g.movetime - overhead_ms_));
        } else if (left >= 0) {
            const int mtg = g.movestogo > 0 ? std::min(g.movestogo, 40) : 30;
            const double share = static_cast<double>(left) / mtg + 0.75 * static_cast<double>(inc);
            const double most = static_cast<double>(left) / 3.0 - overhead_ms_;  // never more than a third
            b.plan_ms = std::max(0.0, std::min(share, static_cast<double>(left) / 4.0) - overhead_ms_);
            b.limit_ms = std::max(b.plan_ms, std::min(3.0 * b.plan_ms, most));
            b.limit_ms = std::max(b.limit_ms, 1.0);
        }
        return b;
    }

    int simulations_for(const GoParams& g) const {
        if (g.nodes > 0) return g.nodes;
        if (g.infinite) return INFINITE_SIMULATIONS;
        const Budget b = budget(g);
        if (b.plan_ms < 0) return cfg_.n_simulations;
        const double sims = b.plan_ms / 1000.0 * nps_;
        return static_cast<int>(std::clamp(sims, 8.0, 100000.0));
    }

    void go(std::istringstream& in) {
        GoParams g;
        std::string w;
        while (in >> w) {
            if (w == "wtime") in >> g.wtime;
            else if (w == "btime") in >> g.btime;
            else if (w == "winc") in >> g.winc;
            else if (w == "binc") in >> g.binc;
            else if (w == "movetime") in >> g.movetime;
            else if (w == "movestogo") in >> g.movestogo;
            else if (w == "nodes") in >> g.nodes;
            else if (w == "infinite") g.infinite = true;
        }
        if (!ensure_loaded()) {
            say("bestmove 0000");
            return;
        }
        if (game_.pos.done() || game_.pos.legal_moves().count == 0) {
            say("info string the game is over");
            say("bestmove 0000");
            return;
        }
        if (ahead_) {
            // "go" again without a new "position": the tree has moved past
            // the engine's last move, the position has not
            tree_.reset_for_new_game();
            ahead_ = false;
        }
        SearchConfig c = cfg_;
        c.n_simulations = simulations_for(g);
        // analysis: until "stop", without the early stop that saves time in
        // a game
        if (g.infinite) c.early_stop_enabled = false;
        const double limit_ms = g.infinite || g.nodes > 0 ? -1 : budget(g).limit_ms;
        {
            std::lock_guard<std::mutex> lk(stop_mutex_);
            stop_ = false;
        }
        searching_ = true;
        searcher_ = std::thread([this, c, g, limit_ms]() { search(c, g, limit_ms); });
    }

    using Clock = std::chrono::steady_clock;

    static double seconds_since(Clock::time_point t0) {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // The most visited child of a node, if any was visited.
    static const MCTSNode* most_visited(const MCTSNode* node) {
        const MCTSNode* best = nullptr;
        if (node == nullptr) return nullptr;
        for (int i = 0; i < node->num_children; i++)
            if (best == nullptr || node->children[i]->N > best->N) best = node->children[i];
        return best != nullptr && best->N > 0 ? best : nullptr;
    }

    // "info" for the move m, with "after", the tree node it leads to (its
    // children are the replies), and q, the search's value of m for the side
    // to move, from -1 to 1. On the search thread, with game_.pos at the root.
    // mate: the moves to a proven mate, positive when the side to move mates,
    // negative when it is mated; 0 for an ordinary score.
    void report(int sims, double s, const Move& m, const MCTSNode* after, float q, int mate) {
        ChessPosition& pos = game_.pos;
        std::string pv = uci_text(pos, m);
        pos.push(m);
        if (const MCTSNode* reply = most_visited(after)) pv += " " + uci_text(pos, reply->move);
        pos.pop();
        const double p = std::min(0.999, std::max(0.001, (q + 1.0) / 2.0));
        const int cp = static_cast<int>(std::lround(400.0 * std::log10(p / (1.0 - p))));
        char info[256];
        std::snprintf(info, sizeof(info), "info depth 1 nodes %d nps %.0f time %.0f score %s %d pv %s", sims,
                      s > 0 ? sims / s : 0.0, s * 1000.0, mate != 0 ? "mate" : "cp", mate != 0 ? mate : cp,
                      pv.c_str());
        say(info);
    }

    // The moves to the mate after the move into "chosen", when the search
    // has proven it (the mate solver; a mate on the board is proven always).
    static int mate_moves(const MCTSNode* chosen) {
        if (chosen == nullptr || chosen->proven == 0) return 0;
        const int plies = chosen->mate_plies + 1;
        return chosen->proven == 1 ? (plies + 1) / 2 : -(plies / 2);
    }

    // The move the search would play now: with the mate solver the shortest
    // proven mate, else the most visited.
    const MCTSNode* current_best() const {
        const MCTSNode* root = tree_.root();
        const MCTSNode* mate = nullptr;
        if (cfg_.mate_solver && root != nullptr)
            for (int i = 0; i < root->num_children; i++) {
                const MCTSNode* c = root->children[i];
                if (c->proven == 1 && (mate == nullptr || c->mate_plies < mate->mate_plies)) mate = c;
            }
        return mate != nullptr ? mate : most_visited(root);
    }

    void search(SearchConfig c, GoParams g, double limit_ms) {
        const auto t0 = Clock::now();
        double last_report = 0.0;
        bool cut = false;  // ended by "stop" or the time limit, not by its simulations
        // between waves of simulations: a line a second, "stop", the limit
        c.between_waves = [&](int sims) {
            const double s = seconds_since(t0);
            if (s - last_report >= 1.0) {
                last_report = s;
                if (const MCTSNode* best = current_best())
                    report(sims, s, best->move, best, best->Q, mate_moves(best));
            }
            cut = stop_.load() || (limit_ms > 0 && s * 1000.0 >= limit_ms);
            return cut;
        };
        ChessPosition& pos = game_.pos;
        auto r = mcts::choose_move(tree_, pos, *evaluator_, c, false, &game_.counts);
        const double s = seconds_since(t0);
        const int sims = r.stats.nodes_visited;
        if (!r.instant_mate && sims >= 32 && s > 0.05) nps_ = 0.6 * nps_ + 0.4 * (sims / s);

        const float q = (r.search_q >= -1.0f && r.search_q <= 1.0f) ? r.search_q : r.root_value;
        // choose_move has moved the tree's root to the move: its children
        // are the replies
        report(sims, s, r.move, tree_.root(), q, r.instant_mate ? 1 : mate_moves(tree_.root()));
        const std::string best = uci_text(pos, r.move);

        if (g.infinite && !cut) {
            // all its simulations done before "stop": the move waits for it
            std::unique_lock<std::mutex> lk(stop_mutex_);
            stop_cv_.wait(lk, [this] { return stop_.load(); });
        }
        say("bestmove " + best);
        // the game stays at the position the program gave; the tree is one
        // move ahead until a "position" with that move
        ahead_ = true;
        ahead_move_ = r.move;
        searching_ = false;
    }

    // "stop": the search ends after its current wave of simulations and gives
    // its move (a "go infinite" that has already done all its simulations
    // gives it at once)
    void request_stop() {
        {
            std::lock_guard<std::mutex> lk(stop_mutex_);
            stop_ = true;
        }
        stop_cv_.notify_all();
    }

    // Before anything that changes the game: the search in flight ends, and a
    // "go infinite" still waiting is released as if "stop" had come.
    void finish() {
        if (searcher_.joinable()) {
            request_stop();
            searcher_.join();
        }
    }

    void bench() {
        if (!ensure_loaded()) return;
        char buf[128];
        std::snprintf(buf, sizeof(buf), "info string %.0f simulations per second", nps_);
        say(buf);
    }

    std::filesystem::path dir_;
    std::string network_ = DEFAULT_NETWORK;
    int threads_ = 0;
    int overhead_ms_ = 100;
    SearchConfig cfg_;
    std::unique_ptr<InferenceEngine> infer_;
    std::unique_ptr<IEvaluator> evaluator_;
    bool loaded_ = false;
    double nps_ = 50.0;
    MctsTree tree_;
    Game game_;
    // After a search the tree's root is past the engine's move (choose_move
    // moves it), while game_ stays at the position the program gave: ahead_
    // until a "position" brings that move, or another "go" resets the tree.
    bool ahead_ = false;
    Move ahead_move_{};
    std::thread searcher_;
    std::atomic<bool> searching_{false};
    std::atomic<bool> stop_{false};
    std::mutex stop_mutex_;
    std::condition_variable stop_cv_;
};

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::ios::sync_with_stdio(false);
    // cin is tied to cout by default: every getline would flush cout from
    // this thread, outside say()'s lock, while the search thread may be
    // writing, and a line could then come out twice or broken. say() flushes.
    std::cin.tie(nullptr);
    init_engine_tables();
    // LR1 plays underpromotions as moves of their own (its network has the head)
    movegen::set_underpromotion(true);
    Engine engine(exe_dir(argv[0]));
    engine.loop();
    return 0;
}
