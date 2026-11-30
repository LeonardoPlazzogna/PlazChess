// Behavior checks of the parts that can be wrong without anything failing:
// a mistake there only makes the engine learn or measure the wrong thing.
// The structural checks (mcts_selfcheck, selfplay_selfcheck, ...) verify that
// the data is well formed; these verify that it MEANS what the training and
// the search assume. All on the CPU, no LibTorch.
//
//   1. Canonical frame: with Black to move the network sees the mirror of the
//      equivalent White position (pieces, castling rights), and Black's moves
//      map to the mirrored White moves.
//   2. Training targets vs inference: the policy cell a training target puts
//      a move in is the cell inference reads that move from, with either
//      color to move; the raw network value is for the side to move.
//   3. Labels: in decisive self-play games every sample has Z = +1 if the
//      side to move went on to win and -1 if it lost, and the turn plane
//      names that side.
//   4. Arena: a win is credited to the side that won, whichever color it
//      played and whichever side (A or B) it was.
//   5. Opening book: every book move is legal where it is played.
//   6. PGN: the Result tag matches the winner for every kind of ending,
//      tablebase adjudications included.
//   7. Progressive widening: a node with few visits searches the moves the
//      policy prefers, not the ones the move generator lists last.
//   8. Resignation calibration: the per-side resign floors of calibration
//      games agree with the would-be resignation the engine records.
//   9. Non-finite network outputs: a NaN value or an infinite logit is
//      replaced and counted before it reaches the search, and a node whose
//      children all score NaN still yields a child.
//  10. Explore temperature: after temp_zero_after_ply plies every searched
//      move is the most visited one; before, moves are sampled.
//  11. Arena tree reuse: with reuse_trees the searches start from visits
//      carried over from the previous move; without it they never do.
//  12. Dirichlet noise at the root never makes a prior non-finite, with the
//      arena's weight 0 and explore's 0.25, on roots with 1 and 3 moves.
//  13. Search value targets: every self-play sample carries the search's Q
//      from the side to move's point of view, or -2 where nothing was
//      searched (the policy-only opening plies); also when games are
//      sub-sampled.
//  14. Repetition: with --repetition-draw a position already seen in the game
//      or along the line is a draw inside the search, in the batched and in
//      the single-leaf search; without it, it is valued like any other.
//  15. Opening book from a file: SAN lines convert to the right moves; a
//      loaded book is followed up to a random exit (--book-min-plies), and
//      the first move after an early exit is compared with the theory.
//  16. Games against a UCI engine (uci-match): against Stockfish, when one is
//      found ($PLAZ_UCI_ENGINE or ~/stockfish/sf_19), every game ends with a
//      result, from its opening, with only legal moves; skipped otherwise.
//  17. Inference stall: a request whose answer never comes, with no batch
//      answered at all, is reported after the stall timeout (instead of the
//      worker waiting forever); with a running engine nothing is reported.
//  18. Underpromotions (--underpromotion): each promotion is four moves
//      (queen, rook, bishop, knight), the queen with the plain index; the
//      pawn becomes the chosen piece; the incremental zobrist key equals
//      the recomputed one through random games full of promotions, and
//      popping restores the position; FEN round trips.
//  19. Underpromotions in the search: the network priors with a promotion
//      head equal the ones computed here from the rules written out, for
//      both colors; a network without the head gives the underpromotions
//      nothing and the queen what it had; with the option off a network
//      with the head gives what one without it does; a network preferring
//      the knight makes the search promote to a knight, for both colors; a
//      mate only a knight promotion gives is found; the heuristic ranks
//      queen, knight, rook, bishop; SAN names the piece.
//  20. Training targets for the promoted piece (PP): from hand-built visits
//      PF/PD put the four pieces in one cell and PP splits it, for both
//      colors, with the numbers written out; the PP cell a target puts a
//      piece in is the one inference reads it from; in self-play the PP
//      rows are non-zero exactly at the promotions of the side to move
//      (read back from the input planes and PF/PD), also when games are
//      sub-sampled; a policy-only sample is the one worked out from the
//      known distribution, label smoothing included; without the option
//      there is no PP.
//  21. Notation of promotions: with --underpromotion each of the 24
//      promotions of two positions (one per color, captures both ways and
//      straight) has the SAN and the UCI text written out, and SAN, UCI and
//      a book line read back to the same move; without the option SAN
//      promotions and UCI pieces are refused or read as a queen.
//  22. Tablebases: in positions where only an underpromotion keeps the best
//      result (found by tools/underpromotion_scan: a rook to avoid
//      stalemate, a knight fork, a knight that saves a draw), the tables
//      say so and the DTZ policy plays that piece, for both colors; without
//      the option the queen takes its place. Where the queen wins as fast as
//      another piece (same DTZ), the DTZ policy keeps the queen alone. Skipped without tablebases
//      ($PLAZ_SYZYGY or ~/syzygy/3-4-5).

#include "arena_worker.hpp"
#include "canonical.hpp"
#include "chess_position.hpp"
#include "encoder.hpp"
#include "engine_init.hpp"
#include "evaluator_material.hpp"
#include "fake_backend.hpp"
#include "finite_bits.hpp"
#include "heuristic_evaluator.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "movegen.hpp"
#include "opening_book.hpp"
#include "mcts_search.hpp"
#include "mcts_tree.hpp"
#include "pgn.hpp"
#include "policy_targets.hpp"
#include "san.hpp"
#include "selfplay_worker.hpp"
#include "uci_engine.hpp"
#include "syzygy.hpp"
#include "uci_match.hpp"
#include "untried_pool.hpp"
#include "zobrist.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

bool g_all_ok = true;

void report(const char* name, bool ok, const std::string& detail) {
    std::printf("[%s] %-58s %s\n", ok ? "OK  " : "FAIL", name, detail.c_str());
    g_all_ok = g_all_ok && ok;
}

std::string san_of(const std::vector<Move>& history, const Move& m) {
    std::vector<Move> h = history;
    h.push_back(m);
    return san::san_list_from_moves(h).back();
}

// Replays a SAN line from the initial position; exits on an illegal move.
std::vector<Move> replay(const std::vector<std::string>& sans, ChessPosition* pos) {
    std::vector<Move> history;
    pos->reset();
    for (const auto& want : sans) {
        auto legal = pos->legal_moves();
        bool found = false;
        for (int i = 0; i < legal.count && !found; i++) {
            Move m = index_to_move(legal.moves[i]);
            if (san_of(history, m) == want) {
                history.push_back(m);
                pos->push(m);
                found = true;
            }
        }
        if (!found) { std::fprintf(stderr, "move %s not legal here\n", want.c_str()); std::exit(2); }
    }
    return history;
}

Move find_move(const std::vector<Move>& history, const ChessPosition& pos, const std::string& want) {
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++) {
        Move m = index_to_move(legal.moves[i]);
        if (san_of(history, m) == want) return m;
    }
    std::fprintf(stderr, "move %s not legal here\n", want.c_str());
    std::exit(2);
}

// ---------------------------------------------------------------- 1
void check_canonical_mirror() {
    // A: 1.e4, Black to move. B: 1.Nf3 e6 2.Ng1 e5, White to move: a black
    // pawn on e5 and everything else on its initial square. B's board is A's
    // with colors swapped and ranks flipped, with the same castling rights
    // (EP, history and the turn plane legitimately differ).
    ChessPosition a, b;
    auto ha = replay({"e4"}, &a);
    auto hb = replay({"Nf3", "e6", "Ng1", "e5"}, &b);
    if (a.state().side_to_move != 1 || b.state().side_to_move != 0) {
        report("canonical: test positions", false, "A must have Black to move, B White");
        return;
    }
    std::array<float, feature::FEATURE_SIZE> xa{}, xb{};
    encoder::encode_position_stm(a, &xa);
    encoder::encode_position_stm(b, &xb);
    int diff = 0;
    for (int plane : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16})
        for (int sq = 0; sq < 64; sq++)
            if (xa[plane * 64 + sq] != xb[plane * 64 + sq]) diff++;
    report("canonical: Black's board = mirrored White board", diff == 0,
           diff == 0 ? "pieces and castling planes identical" : std::to_string(diff) + " cells differ");

    Move a_e5 = find_move(ha, a, "e5"), b_e4 = find_move(hb, b, "e4");
    uint16_t canon = canonical::canon_move_index(move_to_index(a_e5), /*flip=*/true);
    report("canonical: 1...e5 for Black = 1.e4 for White", canon == move_to_index(b_e4),
           "canonical index " + std::to_string(canon) + " vs " + std::to_string(move_to_index(b_e4)));

    // Castling rights from the side to move's point of view: after 1.Nf3 Nc6
    // 2.Rg1 Nb8 3.Rh1 White has lost K-side castling. With Black to move the
    // planes must read own K, own Q, opponent K, opponent Q = 1, 1, 0, 1;
    // after 3...Nc6, with White to move, 0, 1, 1, 1.
    ChessPosition c;
    replay({"Nf3", "Nc6", "Rg1", "Nb8", "Rh1"}, &c);
    std::array<float, feature::FEATURE_SIZE> xc{};
    encoder::encode_position_stm(c, &xc);
    ChessPosition d;
    replay({"Nf3", "Nc6", "Rg1", "Nb8", "Rh1", "Nc6"}, &d);
    std::array<float, feature::FEATURE_SIZE> xd{};
    encoder::encode_position_stm(d, &xd);
    auto rights = [](const std::array<float, feature::FEATURE_SIZE>& x) {
        std::string r;
        for (int plane = feature::PLANE_CASTLE_K; plane < feature::PLANE_CASTLE_K + 4; plane++)
            r += x[plane * 64] > 0.5f ? '1' : '0';
        return r;
    };
    report("canonical: castling planes are the side to move's", rights(xc) == "1101" && rights(xd) == "0111",
           "Black to move " + rights(xc) + " (want 1101), White to move " + rights(xd) + " (want 0111)");
}

// ---------------------------------------------------------------- 2
// Network stand-in that puts all the policy mass on one (from, to) cell of
// its output and returns a fixed raw value.
class SpikeBackend : public IModelBackend {
public:
    int from = 0, to = 0;
    float value = 0.5f;
    void forward(const float*, int n, float* out_from, float* out_delta, float* out_values) override {
        for (int i = 0; i < n; i++) {
            std::fill(out_from + static_cast<size_t>(i) * 64, out_from + static_cast<size_t>(i + 1) * 64, 0.0f);
            std::fill(out_delta + static_cast<size_t>(i) * 4096, out_delta + static_cast<size_t>(i + 1) * 4096, 0.0f);
            out_from[static_cast<size_t>(i) * 64 + from] = 12.0f;
            out_delta[static_cast<size_t>(i) * 4096 + static_cast<size_t>(from) * 64 + to] = 12.0f;
            out_values[i] = value;
        }
    }
};

void check_targets_vs_inference() {
    auto backend = std::make_unique<SpikeBackend>();
    SpikeBackend* spike = backend.get();
    InferenceEngine engine(std::move(backend), /*max_batch=*/8, /*flush_us=*/0);
    engine.start();
    InferenceEngineEvaluator evaluator(engine, 8);

    std::mt19937 rng(20261015);
    int tested = 0, wrong_policy = 0, wrong_value = 0, black_tested = 0;
    for (int game = 0; game < 6; game++) {
        ChessPosition pos;
        pos.reset();
        for (int ply = 0; ply < 40; ply++) {
            auto legal = pos.legal_moves();
            if (legal.count == 0) break;
            bool black = pos.state().side_to_move == 1;
            for (int k = 0; k < std::min(legal.count, 6); k++) {
                Move m = index_to_move(legal.moves[(k * 7 + ply) % legal.count]);
                // Where the training target puts this move.
                std::vector<float> pf(64), pd(64 * 64);
                policy_targets::build_pf_pd({{m, 1.0f}}, pf.data(), pd.data(), /*flip=*/black);
                int f = static_cast<int>(std::max_element(pf.begin(), pf.end()) - pf.begin());
                int t = static_cast<int>(std::max_element(pd.begin() + f * 64, pd.begin() + (f + 1) * 64) -
                                         (pd.begin() + f * 64));
                spike->from = f;
                spike->to = t;
                // Which move inference reads from that cell.
                MCTSNode node{};
                float v = 0.0f;
                evaluator.expand_and_evaluate(&node, pos, /*root_perspective=*/1, &v);
                int best = 0;
                for (int i = 1; i < node.num_untried; i++)
                    if (node.untried[i].prior > node.untried[best].prior) best = i;
                if (!(node.untried[best].move == m)) wrong_policy++;
                // Raw value 0.5 means "for the side to move": from White's
                // point of view it is +0.5 with White to move, -0.5 with Black.
                if (std::fabs(v - (black ? -0.5f : 0.5f)) > 1e-6f) wrong_value++;
                untried_pool::release(node.untried, node.capacity_untried);
                tested++;
                if (black) black_tested++;
            }
            pos.push(index_to_move(legal.moves[std::uniform_int_distribution<int>(0, legal.count - 1)(rng)]));
        }
    }
    engine.stop();
    report("targets vs inference: same policy cell, both colors", tested > 0 && wrong_policy == 0,
           std::to_string(tested) + " moves (" + std::to_string(black_tested) + " with Black to move), " +
               std::to_string(wrong_policy) + " read from another cell");
    report("inference: raw value is for the side to move", wrong_value == 0,
           std::to_string(wrong_value) + " of " + std::to_string(tested) + " with the wrong sign");
}

// ---------------------------------------------------------------- 3
void check_labels(bool on_search) {
    const std::string sfx = on_search ? " [search value]" : "";
    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/77);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 64;
    cfg.mcts_cfg.c_puct = 1.5f;
    cfg.mcts_cfg.max_depth = 24;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.mcts_cfg.root_dirichlet_alpha = 0.3f;
    cfg.mcts_cfg.root_dirichlet_eps = 0.25f;
    cfg.max_plies = 200;
    cfg.open_policy_plies = 4;
    cfg.quickdraw_halfmoves = 0;
    cfg.resign_enable = true;           // resignation makes decisive games quick here
    cfg.resign_after_plies = 10;
    cfg.resign_value = -0.5f;           // tanh(material/10): about 5.5 pawns down
    cfg.resign_consec_ply = 4;
    cfg.resign_on_search = on_search;
    cfg.draw_penalty = 0.12f;
    cfg.max_samples_per_game = 60;      // also exercises the sub-sampling

    int decisive = 0, draws = 0, samples = 0, bad_z = 0, bad_turn = 0, bad_draw = 0, bad_winner = 0;
    for (int g = 0; g < 200 && (decisive < 4 || draws < 2); g++) {
        auto out = worker.play_one_game(cfg, 5000 + g);
        const auto& A = out.arrays;
        // The winner from the game itself, not from the worker: replay the
        // moves; after a checkmate or a resignation the side to move in the
        // final position is the one that lost.
        ChessPosition end;
        end.reset();
        for (const auto& m : out.moves) end.push(m);
        int true_winner = 0;
        using T = game_rules::Termination;
        if (out.termination == T::Checkmate || out.termination == T::Resign) true_winner = -end.current_player();
        if (out.termination == T::Checkmate && (end.has_legal_moves() || !end.in_check(end.current_player())))
            bad_winner++;  // not actually a checkmate
        if (out.winner != true_winner) bad_winner++;
        for (int i = 0; i < A.n; i++) {
            float turn = A.X[static_cast<size_t>(i) * feature::FEATURE_SIZE + feature::PLANE_TURN * 64];
            if (turn != 0.0f && turn != 1.0f) bad_turn++;
            int side = turn > 0.5f ? 1 : -1;  // plane 12 = 1 with White to move
            float z = A.Z[i];
            if (true_winner != 0) {
                if (std::fabs(z - (side == true_winner ? 1.0f : -1.0f)) > 1e-6f) bad_z++;
            } else if (std::fabs(z + cfg.draw_penalty) > 1e-6f) {
                bad_draw++;
            }
            samples++;
        }
        if (true_winner != 0) decisive++; else draws++;
    }
    report(("labels: the winner is the side that mated or did not resign" + sfx).c_str(), decisive > 0 && bad_winner == 0,
           std::to_string(decisive) + " decisive games replayed, " + std::to_string(bad_winner) + " wrong winners");
    report(("labels: Z = +1 for the side to move that won, -1 that lost" + sfx).c_str(), decisive > 0 && bad_z == 0 && bad_turn == 0,
           std::to_string(samples) + " samples, " + std::to_string(bad_z) + " wrong Z, " +
               std::to_string(bad_turn) + " bad turn planes");
    report(("labels: draws get -draw_penalty for both sides" + sfx).c_str(), draws > 0 && bad_draw == 0,
           std::to_string(draws) + " drawn games, " + std::to_string(bad_draw) + " wrong Z");
}

// ---------------------------------------------------------------- 4
// A side that values every position as lost for itself, so it resigns as
// soon as the resign rule allows; same priors as the material evaluator.
class ResignerEvaluator : public IEvaluator {
public:
    void expand(MCTSNode* node, const ChessPosition& pos) override { base_.expand(node, pos); }
    bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos, int, float* v) override {
        base_.expand(node, pos);
        *v = -1.0f;
        return true;
    }
    float evaluate(const ChessPosition&, int) override { return -1.0f; }
    bool supports_batch() const override { return false; }
    std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition& pos) override {
        return base_.extract_features(pos);
    }
    void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& f,
                       const std::vector<int8_t>&, int, std::vector<float>* out) override {
        out->assign(f.size(), -1.0f);
    }
private:
    MaterialEvaluator base_;
};

void check_arena_attribution(bool on_search) {
    const std::string sfx = on_search ? " [search value]" : "";
    // Material evaluator against a side that resigns at once: every game must
    // be credited to the material side, whether it is A or B and whichever
    // color it has. Resignation and checkmate share the winner formula
    // (winner = the side NOT to move at the end), so this covers both.
    MaterialEvaluator good;
    ResignerEvaluator bad;
    ArenaWorker::ArenaConfig cfg;
    SearchConfig s;
    s.n_simulations = 32;
    s.max_depth = 8;
    s.pw_c = 3.0f;
    cfg.cfg_a = s;
    cfg.cfg_b = s;
    cfg.max_plies = 60;
    cfg.open_policy_plies = 0;
    cfg.quickdraw_halfmoves = 0;
    cfg.resign_enable = true;
    cfg.resign_after_plies = 2;
    cfg.resign_consec_ply = 2;
    cfg.resign_on_search = on_search;

    int wins[2][2] = {{0, 0}, {0, 0}}, games[2][2] = {{0, 0}, {0, 0}}, resigned = 0;
    for (int good_is_a = 0; good_is_a < 2; good_is_a++) {
        ArenaWorker worker(good_is_a ? static_cast<IEvaluator&>(good) : static_cast<IEvaluator&>(bad),
                           good_is_a ? static_cast<IEvaluator&>(bad) : static_cast<IEvaluator&>(good), 99);
        for (int g = 0; g < 8; g++) {
            cfg.a_plays_white = (g % 2 == 0);
            auto out = worker.play_one_game(cfg, 9000 + g);
            int good_result = good_is_a ? out.result : -out.result;  // +1 = the material side won
            bool good_white = (good_is_a != 0) == cfg.a_plays_white;
            if (good_result > 0) wins[good_is_a][good_white]++;
            if (out.termination == game_rules::Termination::Resign) resigned++;
            games[good_is_a][good_white]++;
            if (std::getenv("BEHAVIOR_VERBOSE"))
                std::printf("  arena game: material side is %s/%s, result %+d (%s, %d plies)\n",
                            good_is_a ? "A" : "B", good_white ? "White" : "Black", good_result,
                            game_rules::termination_name(out.termination), out.ply_count);
        }
    }
    bool ok = resigned == 16;
    std::string detail;
    for (int a = 0; a < 2; a++)
        for (int w = 0; w < 2; w++) {
            ok = ok && wins[a][w] == games[a][w];
            char buf[48];
            std::snprintf(buf, sizeof buf, "%s/%s %d/%d  ", a ? "A" : "B", w ? "White" : "Black", wins[a][w], games[a][w]);
            detail += buf;
        }
    report(("arena: the winner is credited, any side and color" + sfx).c_str(), ok,
           "material side won " + detail + "(" + std::to_string(resigned) + "/16 by resignation)");
}

// ---------------------------------------------------------------- 5
void check_opening_book() {
    int lines = 0, moves = 0, illegal = 0;
    for (const auto& line : opening_book::lines()) {
        ChessPosition pos;
        pos.reset();
        for (const auto& m : line) {
            auto legal = pos.legal_moves();
            bool ok = false;
            for (int i = 0; i < legal.count && !ok; i++) ok = index_to_move(legal.moves[i]) == m;
            if (!ok) { illegal++; break; }
            pos.push(m);
            moves++;
        }
        lines++;
    }
    report("opening book: every move legal where it is played", illegal == 0,
           std::to_string(lines) + " lines, " + std::to_string(moves) + " moves, " + std::to_string(illegal) + " illegal");
}

// ---------------------------------------------------------------- 6
void check_pgn_result() {
    using T = game_rules::Termination;
    struct Case { T term; int winner; const char* want; };
    const Case cases[] = {
        {T::Checkmate, 1, "1-0"}, {T::Checkmate, -1, "0-1"}, {T::Resign, 1, "1-0"}, {T::Resign, -1, "0-1"},
        {T::Tablebase, 1, "1-0"}, {T::Tablebase, -1, "0-1"}, {T::Tablebase, 0, "1/2-1/2"},
        {T::Threefold, 0, "1/2-1/2"}, {T::Stalemate, 0, "1/2-1/2"}, {T::PlyLimit, 0, "1/2-1/2"}};
    int wrong = 0;
    std::string detail;
    for (const auto& c : cases) {
        auto tr = pgn::map_termination_and_result(c.term, c.winner);
        if (tr.result_str != c.want) {
            wrong++;
            detail += std::string(game_rules::termination_name(c.term)) + "/" + std::to_string(c.winner) + " -> " +
                      tr.result_str + " ";
        }
    }
    report("pgn: Result tag matches the winner, tablebase included", wrong == 0,
           wrong == 0 ? "10 endings" : detail);
}

// ---------------------------------------------------------------- 7
// A policy with 90% of its mass on one move and the rest spread evenly, value
// 0 everywhere: with few simulations the search can only play a move it has
// admitted. Admitted by prior, the favourite comes first wherever the move
// generator lists it; admitted in generation order, a favourite listed early
// would not even be considered in 8 simulations.
class SpikePriorEvaluator : public IEvaluator {
public:
    uint16_t favourite = 0;
    void expand(MCTSNode* node, const ChessPosition& pos) override {
        auto legal = pos.legal_moves();
        node->capacity_untried = std::max(1, legal.count);
        node->untried = untried_pool::alloc(node->capacity_untried);
        node->num_untried = legal.count;
        for (int i = 0; i < legal.count; i++) {
            node->untried[i].move = index_to_move(legal.moves[i]);
            node->untried[i].prior = legal.moves[i] == favourite ? 0.9f : 0.1f / static_cast<float>(std::max(1, legal.count - 1));
            node->untried[i].repeat_penalty = 0.0f;
        }
        node->expanded = true;
    }
    bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos, int, float* v) override {
        expand(node, pos);
        *v = 0.0f;
        return true;
    }
    float evaluate(const ChessPosition&, int) override { return 0.0f; }
    bool supports_batch() const override { return false; }
    std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition&) override { return {}; }
    void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& f, const std::vector<int8_t>&, int,
                       std::vector<float>* out) override {
        out->assign(f.size(), 0.0f);
    }
};

void check_widening_order() {
    ChessPosition pos;
    pos.reset();
    auto legal = pos.legal_moves();
    SearchConfig s;
    s.n_simulations = 8;
    s.c_puct = 1.5f;
    s.max_depth = 8;
    s.pw_c = 3.0f;
    s.pw_alpha = 0.5f;
    s.root_dirichlet_alpha = 0.0f;
    s.early_stop_enabled = false;
    int played = 0;
    std::string detail;
    for (int k : {0, legal.count / 2, legal.count - 1}) {
        SpikePriorEvaluator ev;
        ev.favourite = legal.moves[k];
        MctsTree tree(5);
        auto r = mcts::choose_move(tree, pos, ev, s, /*explore=*/false);
        bool ok = move_to_index(r.move) == ev.favourite;
        played += ok;
        detail += "#" + std::to_string(k) + (ok ? " ok  " : " MISSED  ");
    }
    report("search: few visits go to the moves the policy prefers", played == 3,
           "favourite at generation index " + detail);
}

// ---------------------------------------------------------------- 8
void check_resign_floors(bool on_search) {
    const std::string sfx = on_search ? " [search value]" : "";
    // All games are calibration games: nobody resigns, and each side's floor
    // is the threshold above which it would have. A side recorded as the
    // would-be resigner must have a floor below resign_value; if neither
    // floor is below it, nobody may be recorded.
    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/31);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 48;
    cfg.mcts_cfg.max_depth = 16;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.max_plies = 160;
    cfg.open_policy_plies = 4;
    cfg.quickdraw_halfmoves = 0;
    cfg.resign_enable = true;
    cfg.resign_after_plies = 10;
    cfg.resign_value = -0.5f;
    cfg.resign_consec_ply = 4;
    cfg.resign_disable_prob = 1.0f;
    cfg.resign_on_search = on_search;
    int games = 0, would = 0, sides = 0, bad = 0, resigned = 0;
    for (int g = 0; g < 30; g++) {
        auto out = worker.play_one_game(cfg, 7000 + g);
        games++;
        if (out.termination == game_rules::Termination::Resign) resigned++;
        bool below[2] = {out.resign_floor[0] < cfg.resign_value, out.resign_floor[1] < cfg.resign_value};
        for (int s = 0; s < 2; s++) sides += finite_bits(out.resign_floor[s]) ? 1 : 0;
        if (out.would_resign != 0) {
            would++;
            if (!below[out.would_resign == 1 ? 0 : 1]) bad++;
        } else if (below[0] || below[1]) {
            bad++;
        }
    }
    report(("calibration: resign floors agree with would-be resignations" + sfx).c_str(), bad == 0 && resigned == 0 && would > 0,
           std::to_string(games) + " games, " + std::to_string(sides) + " floors, " + std::to_string(would) +
               " would-be resignations, " + std::to_string(bad) + " disagreements, " + std::to_string(resigned) +
               " actual resignations (want 0)");
}

// ---------------------------------------------------------------- 9
// The fake backend's outputs, with a NaN value in every 5th row and an
// infinite from-logit in every 7th. Without the guard, the NaN values would
// spread through the backups and the transposition table until a node had
// no child with a finite score.
class NonFiniteBackend : public IModelBackend {
public:
    void forward(const float* features, int n, float* from, float* delta, float* values) override {
        fake_.forward(features, n, from, delta, values);
        for (int b = 0; b < n; b++, rows_++) {
            if (rows_ % 5 == 0) values[b] = std::nanf("");
            if (rows_ % 7 == 0) from[static_cast<size_t>(b) * 64 + static_cast<size_t>(rows_ % 64)] = INFINITY;
        }
    }

private:
    FakeBackend fake_{std::chrono::microseconds(0)};
    long long rows_ = 0;
};

// Every node of the subtree has finite statistics and priors.
bool subtree_finite(const MCTSNode* node, int* nodes) {
    if (node == nullptr) return true;
    (*nodes)++;
    bool ok = finite_bits(node->W) && finite_bits(node->Q) && finite_bits(node->prior);
    for (int i = 0; i < node->num_untried; i++) ok = ok && finite_bits(node->untried[i].prior);
    for (int i = 0; i < node->num_children; i++) ok = subtree_finite(node->children[i], nodes) && ok;
    return ok;
}

void check_nonfinite_outputs() {
    InferenceEngine engine(std::make_unique<NonFiniteBackend>(), /*max_batch=*/64, /*flush_us=*/100);
    engine.set_label("check");
    engine.start();
    const long long unscored_before = mcts::unscored_node_count();
    const long long partly_before = mcts::partly_unscored_node_count();
    int plies = 0, illegal = 0, not_finite = 0, nodes = 0;
    {
        InferenceEngineEvaluator ev(engine, /*max_batch_wave=*/32);
        SearchConfig s;
        s.n_simulations = 160;
        s.c_puct = 1.5f;
        s.max_depth = 12;
        s.pw_c = 3.0f;
        s.pw_alpha = 0.5f;
        s.leaf_batch_size = 8;
        s.root_dirichlet_alpha = 0.0f;
        s.early_stop_enabled = false;
        ChessPosition pos;
        pos.reset();
        MctsTree tree(17);
        tree.reset_for_new_game();
        for (int ply = 0; ply < 16 && !pos.done(); ply++) {
            auto r = mcts::choose_move(tree, pos, ev, s, /*explore=*/false);
            auto legal = pos.legal_moves();
            bool found = false;
            for (int i = 0; i < legal.count && !found; i++) found = index_to_move(legal.moves[i]) == r.move;
            if (!found) { illegal++; break; }
            if (!subtree_finite(tree.root(), &nodes)) not_finite++;
            pos.push(r.move);
            plies++;
        }
    }
    engine.stop();
    const long long bad_v = engine.nonfinite_values(), bad_p = engine.nonfinite_policies();
    const long long unscored = mcts::unscored_node_count() - unscored_before;
    const long long partly = mcts::partly_unscored_node_count() - partly_before;
    report("network: non-finite outputs replaced before the search",
           plies == 16 && illegal == 0 && not_finite == 0 && bad_v > 0 && bad_p > 0 && unscored == 0 && partly == 0,
           std::to_string(plies) + " plies, " + std::to_string(nodes) + " nodes checked, " +
               std::to_string(not_finite) + " trees with a non-finite statistic, " + std::to_string(bad_v) +
               " values and " + std::to_string(bad_p) + " policies replaced, " + std::to_string(unscored) +
               " nodes without a scorable child, " + std::to_string(partly) + " with some unscorable");

    // A node whose children all score NaN: the most visited child, not nullptr.
    MCTSNode parent{}, a{}, b{};
    MCTSNode* kids[2] = {&a, &b};
    parent.children = kids;
    parent.num_children = 2;
    parent.N = 4;
    parent.cached_sqrt_n = 2.0f;
    a.N = 1;
    b.N = 3;
    a.prior = b.prior = 0.5f;
    a.Q = b.Q = std::nanf("");
    SearchConfig s;
    MCTSNode* best = mcts::best_child(&parent, s);
    const long long counted = mcts::unscored_node_count() - unscored_before - unscored;
    parent.children = nullptr;  // stack array, not owned
    report("search: a node with only NaN scores still yields a child", best == &b && counted == 1,
           best == nullptr ? std::string("nullptr") : (best == &b ? "most visited child" : "another child"));
}

// ---------------------------------------------------------------- 10
void check_temperature_zero() {
    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/41);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 48;
    cfg.mcts_cfg.max_depth = 16;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.max_plies = 80;
    cfg.open_policy_plies = 4;
    cfg.use_opening_book = false;
    cfg.quickdraw_halfmoves = 0;
    cfg.temp_zero_after_ply = 20;
    int greedy = 0, greedy_off = 0, sampled_off = 0;
    for (int g = 0; g < 8; g++) {
        auto out = worker.play_one_game(cfg, 9100 + g);
        greedy += out.greedy_plies;
        greedy_off += out.greedy_off_most_visited;
        sampled_off += out.sampled_off_most_visited;
    }
    report("explore: the most visited move after the temperature cutoff",
           greedy > 0 && greedy_off == 0 && sampled_off > 0,
           std::to_string(greedy) + " plies at temperature 0, " + std::to_string(greedy_off) +
               " of them not the most visited; " + std::to_string(sampled_off) +
               " sampled moves before the cutoff not the most visited (want > 0)");
}

// ---------------------------------------------------------------- 11
void check_arena_tree_reuse() {
    MaterialEvaluator a, b;
    ArenaWorker::ArenaConfig cfg;
    SearchConfig s;
    s.n_simulations = 64;
    s.max_depth = 12;
    s.pw_c = 3.0f;
    s.pw_alpha = 0.5f;
    cfg.cfg_a = s;
    cfg.cfg_b = s;
    cfg.max_plies = 60;
    cfg.open_policy_plies = 2;
    cfg.quickdraw_halfmoves = 0;
    cfg.resign_enable = false;
    long long reused[2] = {0, 0};
    int plies[2] = {0, 0};
    for (int reuse = 0; reuse < 2; reuse++) {
        cfg.reuse_trees = reuse != 0;
        ArenaWorker worker(a, b, 123);
        for (int g = 0; g < 4; g++) {
            cfg.a_plays_white = (g % 2 == 0);
            auto out = worker.play_one_game(cfg, 4400 + g);
            reused[reuse] += out.reused_visits;
            plies[reuse] += out.ply_count;
        }
    }
    report("arena: trees follow both sides' moves when asked", reused[1] > 0 && reused[0] == 0,
           "root visits carried over: " + std::to_string(reused[1]) + " with reuse (" + std::to_string(plies[1]) +
               " plies), " + std::to_string(reused[0]) + " without (want 0)");
}

// ---------------------------------------------------------------- 12
// Roots with the arena's noise (alpha 0.08, weight 0): the samples are often
// below the smallest normal float, noise/sum is compiled as noise*(1/sum)
// under -ffast-math, 1/sum overflows to inf when the sum is a denormal, and
// 0*inf is NaN; with explore's weight 0.25 the prior would be inf.
void check_dirichlet_noise() {
    MctsTree tree(2024);
    long long bad[2][2] = {{0, 0}, {0, 0}};
    const int trials = 200000;
    for (int e = 0; e < 2; e++) {
        const float eps = e == 0 ? 0.0f : 0.25f;
        for (int m = 0; m < 2; m++) {
            const int moves = m == 0 ? 1 : 3;
            for (int t = 0; t < trials; t++) {
                tree.reset_for_new_game();
                tree.set_root_if_null(Move{}, 1);
                MCTSNode* root = tree.root();
                root->capacity_untried = moves;
                root->untried = untried_pool::alloc(moves);
                root->num_untried = moves;
                for (int i = 0; i < moves; i++) {
                    root->untried[i].move = Move{};
                    root->untried[i].prior = 1.0f / static_cast<float>(moves);
                    root->untried[i].repeat_penalty = 0.0f;
                }
                root->expanded = true;
                tree.apply_dirichlet_noise_to_root(0.08f, eps);
                for (int i = 0; i < moves; i++) bad[e][m] += finite_bits(root->untried[i].prior) ? 0 : 1;
            }
        }
    }
    tree.reset_for_new_game();
    report("search: Dirichlet noise keeps every root prior finite",
           bad[0][0] == 0 && bad[0][1] == 0 && bad[1][0] == 0 && bad[1][1] == 0,
           "non-finite priors in " + std::to_string(trials) + " roots each: weight 0 " + std::to_string(bad[0][0]) +
               " (1 move) " + std::to_string(bad[0][1]) + " (3 moves), weight 0.25 " + std::to_string(bad[1][0]) +
               " (1 move) " + std::to_string(bad[1][1]) + " (3 moves)");
}

// ---------------------------------------------------------------- 13
void check_search_q_targets() {
    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/61);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 64;
    cfg.mcts_cfg.max_depth = 16;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.max_plies = 120;
    cfg.open_policy_plies = 4;
    cfg.use_opening_book = false;
    cfg.quickdraw_halfmoves = 0;
    cfg.max_samples_per_game = 1000;
    cfg.skip_late_shuffle_threshold = 1000;
    const float vals[6] = {1, 3, 3, 5, 9, 0};
    int samples = 0, none = 0, bad_range = 0, unbalanced = 0, sign_ok = 0, games_varying = 0, opening_none = 0;
    for (int g = 0; g < 6; g++) {
        auto out = worker.play_one_game(cfg, 6600 + g);
        const auto& A = out.arrays;
        if (static_cast<int>(A.Q.size()) != A.n) { bad_range++; continue; }
        float first_valid = -3.0f;
        bool varies = false;
        for (int i = 0; i < A.n; i++) {
            float q = A.Q[i];
            samples++;
            if (q == -2.0f) {
                none++;
                if (i < cfg.open_policy_plies) opening_none++;
                continue;
            }
            if (q < -1.0f - 1e-5f || q > 1.0f + 1e-5f) { bad_range++; continue; }
            if (first_valid < -2.5f) first_valid = q; else if (std::fabs(q - first_valid) > 1e-3f) varies = true;
            // material of the side to move from the canonical planes: own 0-5, opponent 6-11
            float mat = 0.0f;
            const float* x = &A.X[static_cast<size_t>(i) * feature::FEATURE_SIZE];
            for (int p = 0; p < 6; p++)
                for (int s = 0; s < 64; s++) mat += vals[p] * (x[p * 64 + s] - x[(p + 6) * 64 + s]);
            if (std::fabs(mat) >= 5.0f) {
                unbalanced++;
                sign_ok += ((q > 0.0f) == (mat > 0.0f)) ? 1 : 0;
            }
        }
        games_varying += varies ? 1 : 0;
    }
    // Every sample is kept in order: the first open_policy_plies have no
    // search, all the others do.
    const bool order_ok = opening_none == 6 * cfg.open_policy_plies && none == opening_none;
    const bool ok = samples > 0 && bad_range == 0 && order_ok && unbalanced > 0 && sign_ok >= 0.9 * unbalanced &&
                    games_varying == 6;
    report("value targets: the search's Q for the side to move", ok,
           std::to_string(samples) + " samples, " + std::to_string(none) + " without a search (the " +
               std::to_string(opening_none) + " policy-only opening plies), " + std::to_string(bad_range) +
               " outside [-1,1]; sign of Q = side up in material in " + std::to_string(sign_ok) + " of " +
               std::to_string(unbalanced) + " unbalanced positions");
}

// Sub-sampled games keep a subset of their positions: each kept sample must
// carry the Q its position had. The same games are played twice (same
// seeds, sub-sampling does not change the play), once recorded in full,
// and each kept position is found in the full record by its input planes.
// The selection today keeps the first positions of a long game (nearly
// every position counts as "interesting"), so the count of
// games whose selection skips positions is reported, not required.
void check_search_q_subsampled() {
    MaterialEvaluator ev_full, ev_sub;
    SelfPlayWorker full(ev_full, /*tree_rng_seed=*/67), cut(ev_sub, /*tree_rng_seed=*/67);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 48;
    cfg.mcts_cfg.max_depth = 16;
    cfg.mcts_cfg.pw_c = 3.0f;
    cfg.mcts_cfg.pw_alpha = 0.5f;
    cfg.max_plies = 300;
    cfg.open_policy_plies = 4;
    cfg.use_opening_book = false;
    cfg.quickdraw_halfmoves = 0;
    cfg.skip_late_shuffle_threshold = 1000;
    SelfPlayWorker::PlayConfig cfg_cut = cfg;
    cfg.max_samples_per_game = 100000;
    cfg_cut.max_samples_per_game = 60;
    int games = 0, cut_games = 0, skipping = 0, kept = 0, unmatched = 0, wrong_q = 0;
    constexpr size_t F = feature::FEATURE_SIZE;
    for (int g = 0; g < 24; g++) {
        auto a = full.play_one_game(cfg, 8800 + g);
        auto b = cut.play_one_game(cfg_cut, 8800 + g);
        games++;
        if (b.arrays.n == a.arrays.n) continue;
        cut_games++;
        bool skips = false;
        int from = 0;
        for (int j = 0; j < b.arrays.n; j++) {
            const float* xb = &b.arrays.X[static_cast<size_t>(j) * F];
            int i = from;
            while (i < a.arrays.n && !std::equal(xb, xb + F, &a.arrays.X[static_cast<size_t>(i) * F])) i++;
            kept++;
            if (i == a.arrays.n) { unmatched++; continue; }
            skips = skips || i != j;
            if (b.arrays.Q[j] != a.arrays.Q[i]) wrong_q++;
            from = i + 1;
        }
        skipping += skips ? 1 : 0;
    }
    report("value targets: the search's Q follows its sample when games are sub-sampled",
           cut_games > 0 && unmatched == 0 && wrong_q == 0,
           std::to_string(games) + " games, " + std::to_string(cut_games) + " cut, " + std::to_string(skipping) +
               " with skipped positions; " + std::to_string(kept) + " kept samples, " + std::to_string(unmatched) +
               " not found in the full game, " + std::to_string(wrong_q) + " with another position's Q");
}

// ---------------------------------------------------------------- 14
// Every position is won for White (+0.8), whatever the search looks at. After
// 1.Nf3 Nf6 2.Ng1 Ng8 the start position is back, White to move: 3.Nf3 would
// repeat the position after 1.Nf3. With --repetition-draw that move is a draw
// (value 0) and the search leaves it; without, it is worth what the others are.
class WhiteWinsEvaluator : public IEvaluator {
public:
    bool batch = false;
    void expand(MCTSNode* node, const ChessPosition& pos) override {
        auto legal = pos.legal_moves();
        node->capacity_untried = std::max(1, legal.count);
        node->untried = untried_pool::alloc(node->capacity_untried);
        node->num_untried = legal.count;
        for (int i = 0; i < legal.count; i++) {
            node->untried[i].move = index_to_move(legal.moves[i]);
            node->untried[i].prior = 1.0f / static_cast<float>(std::max(1, legal.count));
            node->untried[i].repeat_penalty = 0.0f;
        }
        node->expanded = true;
    }
    bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos, int root_perspective, float* v) override {
        expand(node, pos);
        *v = 0.8f * static_cast<float>(root_perspective);
        return true;
    }
    float evaluate(const ChessPosition&, int root_perspective) override {
        return 0.8f * static_cast<float>(root_perspective);
    }
    bool supports_batch() const override { return batch; }
    std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition&) override { return {}; }
    void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& f, const std::vector<int8_t>&,
                       int root_perspective, std::vector<float>* out) override {
        out->assign(f.size(), 0.8f * static_cast<float>(root_perspective));
    }
};

void check_repetition_draw() {
    auto knight = [](int fr, int fc, int tr, int tc) { Move m{}; m.fr = fr; m.fc = fc; m.tr = tr; m.tc = tc; return m; };
    const Move nf3 = knight(0, 6, 2, 5);
    bool ok = true;
    std::string detail;
    for (bool batch : {false, true}) {
        float share[2] = {0.0f, 0.0f}, best_q[2] = {0.0f, 0.0f};
        bool chose_nf3[2] = {false, false};
        int children = 0;
        for (int rule = 0; rule < 2; rule++) {
            ChessPosition pos;
            pos.reset();
            for (Move m : {nf3, knight(7, 6, 5, 5), knight(2, 5, 0, 6), knight(5, 5, 7, 6)}) pos.push(m);
            WhiteWinsEvaluator ev;
            ev.batch = batch;
            SearchConfig s;
            s.n_simulations = 400;
            s.c_puct = 1.5f;
            s.max_depth = 6;
            s.pw_c = 100.0f;  // every move of the root gets a child
            s.pw_alpha = 0.5f;
            s.policy_temperature = 0.0f;
            s.root_dirichlet_alpha = 0.0f;
            s.early_stop_enabled = false;
            s.repetition_draw = rule == 1;
            MctsTree tree(11);
            auto r = mcts::choose_move(tree, pos, ev, s, /*explore=*/false);
            children = static_cast<int>(r.root_policy_clean.size());
            for (const auto& mv : r.root_policy_clean)
                if (mv.first == nf3) share[rule] = mv.second;
            chose_nf3[rule] = r.move == nf3;
            best_q[rule] = r.search_q;
        }
        const bool here = children >= 18 && share[0] >= 0.5f / children && share[1] < 0.25f * share[0] &&
                          !chose_nf3[1] && best_q[1] >= 0.7f && best_q[0] >= 0.7f;
        ok = ok && here;
        char buf[200];
        std::snprintf(buf, sizeof(buf), "%s: visits to 3.Nf3 %.3f without the rule, %.3f with it (of %d moves); best Q %.2f / %.2f   ",
                      batch ? "batched" : "single", share[0], share[1], children, best_q[0], best_q[1]);
        detail += buf;
    }
    report("search: a repeated position is a draw with --repetition-draw", ok, detail);
}

// ---------------------------------------------------------------- 15
void check_book_file() {
    auto uci_of = [](const std::vector<Move>& ms) {
        std::string s;
        for (const Move& m : ms) s += (s.empty() ? "" : " ") + opening_book::to_uci(m);
        return s;
    };
    std::vector<Move> ms;
    struct Case { const char* san; const char* uci; };
    const Case cases[] = {
        {"1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7"},
        {"1. d4 d5 2. c4 dxc4", "d2d4 d7d5 c2c4 d5c4"},
        {"1. d4 Nf6 2. Nf3 e6 3. Nbd2", "d2d4 g8f6 g1f3 e7e6 b1d2"},
        {"1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"},
    };
    int san_ok = 0;
    for (const auto& c : cases) san_ok += opening_book::parse_san_line(c.san, &ms) && uci_of(ms) == c.uci;
    const bool illegal_rejected = !opening_book::parse_san_line("1. e4 Ke2", &ms);

    const std::string path = "/tmp/behavior_checks_book.txt";
    {
        std::ofstream f(path);
        f << "# two lines\n"
          << "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7  # C84 Ruy Lopez\n"
          << "d2d4 d7d5 c2c4 e7e6  # D30 Queen's Gambit Declined\n";
    }
    std::string err;
    const size_t loaded = opening_book::load_file(path, &err);
    MaterialEvaluator evaluator;
    SelfPlayWorker worker(evaluator, /*tree_rng_seed=*/71);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 16;
    cfg.mcts_cfg.max_depth = 8;
    cfg.max_plies = 24;
    cfg.open_policy_plies = 0;
    cfg.use_opening_book = true;
    cfg.book_prob = 1.0f;
    cfg.book_plies = 40;
    cfg.quickdraw_halfmoves = 0;
    std::set<int> exits;
    int games = 0, off_line = 0, early = 0, flagged = 0, fixed_bad = 0;
    for (int mode = 0; mode < 2; mode++) {
        cfg.book_min_plies = mode == 0 ? 2 : -1;
        for (int g = 0; g < 30; g++) {
            auto out = worker.play_one_game(cfg, 7700 + g);
            games++;
            const auto& lines = opening_book::lines();
            const std::vector<Move>* line = nullptr;
            for (const auto& l : lines)
                if (!out.moves.empty() && l[0] == out.moves[0]) line = &l;
            if (line == nullptr || out.book_exit < 0) { off_line++; continue; }
            for (int i = 0; i < out.book_exit && i < static_cast<int>(out.moves.size()); i++)
                if (!(out.moves[i] == (*line)[i])) { off_line++; break; }
            const bool is_early = out.book_exit < static_cast<int>(line->size());
            early += is_early;
            flagged += is_early == out.book_left_early;
            if (mode == 0) exits.insert(out.book_exit);
            else fixed_bad += out.book_exit != static_cast<int>(line->size());
        }
    }
    opening_book::use_builtin_lines();
    std::remove(path.c_str());
    const bool ok = san_ok == 4 && illegal_rejected && loaded == 2 && off_line == 0 && exits.size() >= 3 &&
                    early > 0 && flagged == games && fixed_bad == 0;
    report("opening book from a file, random exit", ok,
           "SAN lines " + std::to_string(san_ok) + "/4, illegal rejected " + (illegal_rejected ? "yes" : "NO") +
               ", loaded " + std::to_string(loaded) + ", games off their line " + std::to_string(off_line) +
               ", distinct exits " + std::to_string(exits.size()) + ", early exits " + std::to_string(early) +
               " (flagged " + std::to_string(flagged) + "/" + std::to_string(games) + "), fixed exit wrong " +
               std::to_string(fixed_bad));
}

// ---------------------------------------------------------------- 16
void check_uci_match() {
    std::string path;
    if (const char* env = std::getenv("PLAZ_UCI_ENGINE")) path = env;
    if (path.empty()) {
        const char* home = std::getenv("HOME");
        std::string guess = std::string(home ? home : "") + "/stockfish/sf_19/stockfish/stockfish-linux-x86-64-universal";
        if (std::filesystem::exists(guess)) path = guess;
    }
    if (path.empty()) {
        report("uci-match: games against a UCI engine", true, "skipped: no UCI engine found");
        return;
    }
    UciEngine uci;
    std::string err;
    const bool started = uci.start(path, {{"Threads", "1"}, {"Hash", "16"}}, &err);
    MaterialEvaluator evaluator;
    UciMatchWorker worker(evaluator, uci, 91);
    UciMatchWorker::Config cfg;
    cfg.search.n_simulations = 32;
    cfg.search.max_depth = 8;
    cfg.search.policy_temperature = 0.0f;
    cfg.search.root_dirichlet_alpha = 0.0f;
    cfg.go_args = "nodes 2000";
    cfg.max_plies = 80;
    int games = 0, errors = 0, bad = 0, decisive = 0;
    std::string first_err = err;
    const auto& lines = opening_book::lines();
    for (int g = 0; started && g < 4; g++) {
        std::vector<Move> opening(lines[static_cast<size_t>(g / 2)].begin(), lines[static_cast<size_t>(g / 2)].begin() + 4);
        auto out = worker.play_one_game(cfg, opening, g % 2 == 0);
        games++;
        if (out.error) {
            errors++;
            if (first_err.empty()) first_err = out.error_text;
            continue;
        }
        decisive += out.result != 0;
        // replay: the opening first, then every move legal where it was played
        ChessPosition pos;
        pos.reset();
        for (size_t i = 0; i < out.moves.size(); i++) {
            if (i < opening.size() && !(out.moves[i] == opening[i])) { bad++; break; }
            auto legal = pos.legal_moves();
            bool found = false;
            for (int k = 0; k < legal.count; k++) found = found || legal.moves[k] == move_to_index(out.moves[i]);
            if (!found) { bad++; break; }
            pos.push(out.moves[i]);
        }
        if (out.termination == game_rules::Termination::None) bad++;
    }
    uci.stop();
    report("uci-match: games against a UCI engine", started && games == 4 && errors == 0 && bad == 0,
           std::to_string(games) + " games against Stockfish at 2000 nodes, " + std::to_string(decisive) +
               " decisive, " + std::to_string(errors) + " errors, " + std::to_string(bad) + " with a bad move or ending" +
               (first_err.empty() ? "" : " (" + first_err + ")"));
}

// ---------------------------------------------------------------- 17
void check_inference_stall() {
    // An engine whose inference thread never starts: no batch is ever answered.
    InferenceEngine stuck(std::make_unique<FakeBackend>(std::chrono::microseconds(0)), 64, 100);
    stuck.set_stall_limits(/*timeout_s=*/2, /*step_ms=*/250);
    InferenceRequest req;
    req.n_legal = 0;
    std::string message;
    int calls = 0;
    stuck.set_stall_handler([&](const std::string& m) {
        calls++;
        message = m;
        mark_ready(&req);  // lets the wait end
    });
    const auto t0 = std::chrono::steady_clock::now();
    stuck.submit_async(&req);
    stuck.wait(&req);
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool reported = calls == 1 && message.find("submitted 1, answered 0") != std::string::npos &&
                          waited >= 1.9 && waited < 5.0;

    // A running engine: answers come, nothing is reported.
    InferenceEngine live(std::make_unique<FakeBackend>(std::chrono::microseconds(0)), 64, 100);
    live.set_stall_limits(2, 250);
    int live_calls = 0;
    live.set_stall_handler([&](const std::string&) { live_calls++; });
    live.start();
    for (int i = 0; i < 50; i++) {
        InferenceRequest r;
        r.n_legal = 0;
        live.submit_and_wait(&r);
    }
    live.stop();
    report("inference: a stall is reported instead of waiting forever", reported && live_calls == 0,
           "stuck engine reported after " + std::to_string(waited).substr(0, 4) + " s (" +
               std::to_string(calls) + " report: " + message.substr(0, 90) + "...); live engine reports " +
               std::to_string(live_calls));
}

// Positions with promotions for both colors, captures onto the last rank,
// castling rights beside them, and a lone pawn about to promote.
const char* const PROMOTION_FENS[] = {
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
    "r3k2r/1P6/8/8/8/8/1p6/R3K2R w KQkq - 0 1",
    "7k/5P2/6K1/8/8/8/8/8 w - - 0 1",
};

void check_underpromotion() {
    int lists = 0, bad_count = 0, bad_index = 0, bad_piece = 0, bad_fen = 0, bad_key = 0, bad_restore = 0;
    long plies = 0, promotions_played = 0, under_played = 0;
    std::mt19937 rng(20261025);
    for (const char* fen : PROMOTION_FENS) {
        ChessPosition pos;
        std::string err;
        if (!pos.set_fen(fen, &err) || pos.fen() != fen) bad_fen++;
        // off: queen promotions only; on: each one also as rook, bishop, knight
        movegen::set_underpromotion(false);
        auto off = pos.legal_moves();
        movegen::set_underpromotion(true);
        auto on = pos.legal_moves();
        int queen = 0;
        std::multiset<uint16_t> squares;
        for (int i = 0; i < off.count; i++) {
            Move m = index_to_move(off.moves[i]);
            if (std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7)) queen++;
            if (promo_of(off.moves[i]) != 0) bad_index++;
        }
        for (int i = 0; i < on.count; i++) squares.insert(squares_of(on.moves[i]));
        for (int i = 0; i < off.count; i++)  // every index without the option is still there, with its piece variants
            if (std::find(on.moves, on.moves + on.count, off.moves[i]) == on.moves + on.count) bad_index++;
        lists++;
        if (on.count != off.count + 3 * queen || queen == 0) bad_count++;
        for (int i = 0; i < on.count; i++) {  // the pawn becomes the move's piece
            Move m = index_to_move(on.moves[i]);
            const int side = pos.state().side_to_move;
            const bool promotion = std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7);
            if (!promotion && m.promo != 0) bad_index++;
            if (promotion && squares.count(squares_of(on.moves[i])) != 4) bad_index++;
            pos.push(m);
            if (promotion) {
                // board codes (Pawn 1 .. King 6) written out, not promo_piece():
                // queen, rook, bishop, knight
                static constexpr int CODE[4] = {5, 4, 3, 2};
                const int want = CODE[m.promo] * (side == 0 ? 1 : -1);
                if (get_piece_at(pos.state(), m.tr * 8 + m.tc) != want) bad_piece++;
            }
            if (pos.zkey() != zobrist::compute_zkey(pos.state())) bad_key++;
            pos.pop();
        }
        // random games through the promotions: incremental key == recomputed
        for (int g = 0; g < 200; g++) {
            pos.set_fen(fen);
            const uint64_t start = pos.zkey();
            int depth = 0;
            for (; depth < 40; depth++) {
                auto moves = pos.legal_moves();
                if (moves.count == 0) break;
                const uint16_t idx = moves.moves[rng() % moves.count];
                Move m = index_to_move(idx);
                if (std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7)) {
                    promotions_played++;
                    if (m.promo) under_played++;
                }
                pos.push(m);
                plies++;
                if (pos.zkey() != zobrist::compute_zkey(pos.state())) bad_key++;
            }
            for (int i = 0; i < depth; i++) pos.pop();
            if (pos.zkey() != start || pos.fen() != fen) bad_restore++;
        }
    }
    movegen::set_underpromotion(false);
    report("underpromotion: four moves per promotion, the queen's index without piece bits, the right piece",
           bad_count == 0 && bad_index == 0 && bad_piece == 0 && bad_fen == 0,
           std::to_string(lists) + " positions, wrong counts " + std::to_string(bad_count) + ", indices " +
               std::to_string(bad_index) + ", pieces " + std::to_string(bad_piece) + ", FEN round trips " +
               std::to_string(bad_fen));
    report("underpromotion: zobrist key through games with promotions, restored by pop",
           bad_key == 0 && bad_restore == 0 && under_played > 0,
           std::to_string(plies) + " plies, " + std::to_string(promotions_played) + " promotions (" +
               std::to_string(under_played) + " underpromotions), wrong keys " + std::to_string(bad_key) +
               ", wrong restores " + std::to_string(bad_restore));
}

// ---------------------------------------------------------------- 19
bool is_promotion(const ChessPosition& pos, const Move& m) {
    return std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7);
}

// Promotion-head logits with a different softmax over the pieces for every
// (file, direction), so that reading the wrong row shows.
std::vector<float> varied_promo_logits() {
    std::vector<float> l(PROMO_HEAD_SIZE);
    for (int row = 0; row < 24; row++)
        for (int p = 0; p < 4; p++) l[static_cast<size_t>(row) * 4 + p] = 2.0f * std::sin(1.7f * row + 0.9f * p);
    return l;
}

// The priors the evaluator gives the legal moves of pos, by move index.
std::map<uint16_t, float> network_priors(InferenceEngineEvaluator& ev, const ChessPosition& pos) {
    MCTSNode node{};
    float v = 0.0f;
    ev.expand_and_evaluate(&node, pos, /*root_perspective=*/1, &v);
    std::map<uint16_t, float> out;
    for (int i = 0; i < node.num_untried; i++) out[move_to_index(node.untried[i].move)] = node.untried[i].prior;
    untried_pool::release(node.untried, node.capacity_untried);
    return out;
}

// What FakeBackend's logits (fake_backend.cpp) and the promotion head `promo`
// give each legal move, worked out here in double from the rules: ranks
// flipped when Black is to move, files kept, the head's row is (pawn's file,
// to-file - from-file + 1), the piece is Move::promo.
std::map<uint16_t, double> expected_fake_priors(const ChessPosition& pos, const std::vector<float>& promo) {
    auto log_softmax_at = [](const std::vector<double>& x, int k) {
        const double m = *std::max_element(x.begin(), x.end());
        double s = 0.0;
        for (double v : x) s += std::exp(v - m);
        return x[static_cast<size_t>(k)] - m - std::log(s);
    };
    const bool black = pos.state().side_to_move == 1;
    std::vector<double> from(64), row(64), pieces(4);
    for (int i = 0; i < 64; i++) from[i] = 0.01f * static_cast<float>(i % 7);
    auto legal = pos.legal_moves();
    std::map<uint16_t, double> logp;
    for (int k = 0; k < legal.count; k++) {
        const Move m = index_to_move(legal.moves[k]);
        const int fs = (black ? 7 - m.fr : m.fr) * 8 + m.fc, ts = (black ? 7 - m.tr : m.tr) * 8 + m.tc;
        for (int c = 0; c < 64; c++) row[c] = 0.01f * static_cast<float>((fs * 64 + c) % 11);
        double lp = log_softmax_at(from, fs) + log_softmax_at(row, ts);
        if (is_promotion(pos, m)) {
            const int head_row = m.fc * 3 + (m.tc - m.fc + 1);
            for (int p = 0; p < 4; p++) pieces[p] = promo[static_cast<size_t>(head_row) * 4 + p];
            lp += log_softmax_at(pieces, m.promo);
        }
        logp[legal.moves[k]] = lp;
    }
    double mx = -1e300, z = 0.0;
    for (auto& [idx, lp] : logp) mx = std::max(mx, lp);
    for (auto& [idx, lp] : logp) z += std::exp(lp - mx);
    for (auto& [idx, lp] : logp) lp = std::exp(lp - mx) / z;
    return logp;
}

// SpikeBackend with a promotion head that puts knight_logit on the knight
// for every promotion; has_head false: a network without the head.
class SpikePromoBackend : public SpikeBackend {
public:
    bool has_head = true;
    float knight_logit = 6.0f;
    bool forward_with_promo(const float* x, int n, float* f, float* d, float* v, float* promo) override {
        forward(x, n, f, d, v);
        if (!has_head) return false;
        for (int i = 0; i < n * PROMO_HEAD_SIZE; i++) promo[i] = i % 4 == PROMO_KNIGHT ? knight_logit : 0.0f;
        return true;
    }
};

void check_underpromotion_search() {
    // the positions of check 18 and two more with Black to move, plus a few
    // from random games
    std::vector<ChessPosition> positions;
    for (const char* fen : PROMOTION_FENS) {
        positions.emplace_back();
        positions.back().set_fen(fen);
    }
    for (const char* fen : {"r3k2r/1P6/8/8/8/8/1p6/R3K2R b KQkq - 0 1", "8/8/8/8/8/6k1/5p2/7K b - - 0 1"}) {
        positions.emplace_back();
        positions.back().set_fen(fen);
    }
    std::vector<ChessPosition> game_positions;
    std::mt19937 rng(20261026);
    for (int g = 0; g < 3; g++) {
        ChessPosition pos;
        pos.reset();
        for (int ply = 0; ply < 30 && !pos.done(); ply++) {
            if (ply % 5 == 0) game_positions.push_back(pos);
            auto legal = pos.legal_moves();
            pos.push(index_to_move(legal.moves[rng() % legal.count]));
        }
    }

    auto head_backend = std::make_unique<FakeBackend>(std::chrono::microseconds(0));
    const std::vector<float> promo = varied_promo_logits();
    head_backend->set_promo_logits(promo);
    InferenceEngine head_engine(std::move(head_backend), /*max_batch=*/8, /*flush_us=*/0);
    InferenceEngine legacy_engine(std::make_unique<FakeBackend>(std::chrono::microseconds(0)), 8, 0);
    head_engine.start();
    legacy_engine.start();
    InferenceEngineEvaluator head(head_engine, 8), legacy(legacy_engine, 8);

    // 1. head network, option on: the priors worked out here, both colors
    movegen::set_underpromotion(true);
    int promotions[2] = {0, 0}, wrong = 0;
    double worst = 0.0, worst_sum = 0.0;
    for (const auto& pos : positions) {
        const auto got = network_priors(head, pos);
        const auto want = expected_fake_priors(pos, promo);
        double sum = 0.0;
        for (auto& [idx, p] : got) {
            sum += p;
            const double diff = want.count(idx) ? std::fabs(p - want.at(idx)) : 1.0;
            worst = std::max(worst, diff);
            if (diff > 1e-5) wrong++;
            if (is_promotion(pos, index_to_move(idx))) promotions[pos.state().side_to_move]++;
        }
        if (got.size() != want.size()) wrong++;
        worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
    }
    char worst_txt[64];
    std::snprintf(worst_txt, sizeof worst_txt, "%.1e, sums off 1 by at most %.1e", worst, worst_sum);
    report("underpromotion: network priors with the piece head, both colors",
           wrong == 0 && worst_sum < 1e-5 && promotions[0] > 0 && promotions[1] > 0,
           std::to_string(promotions[0]) + " White and " + std::to_string(promotions[1]) +
               " Black promotion moves, " + std::to_string(wrong) + " wrong, largest difference " + worst_txt);

    // 2. network without the head, option on vs off: the queen keeps the
    // probability it had, the other pieces get the floor
    int queen_differ = 0, under_not_zero = 0, unders = 0;
    for (const auto& pos : positions) {
        movegen::set_underpromotion(false);
        const auto off = network_priors(legacy, pos);
        movegen::set_underpromotion(true);
        const auto on = network_priors(legacy, pos);
        for (auto& [idx, p] : on) {
            if (promo_of(idx) != PROMO_QUEEN) {
                unders++;
                if (p > 2e-12f) under_not_zero++;
            } else if (!off.count(idx) || std::fabs(p - off.at(idx)) > 1e-6f * std::max(1.0f, off.at(idx))) {
                queen_differ++;
            }
        }
    }
    report("underpromotion: a network without the piece head plays queens",
           unders > 0 && queen_differ == 0 && under_not_zero == 0,
           std::to_string(unders) + " underpromotions, " + std::to_string(under_not_zero) + " above 1e-12; " +
               std::to_string(queen_differ) + " other moves with a different prior");

    // 3. option off: the head changes nothing
    movegen::set_underpromotion(false);
    int compared = 0, differ = 0;
    for (const auto* list : {&positions, &game_positions})
        for (const auto& pos : *list) {
            const auto a = network_priors(head, pos), b = network_priors(legacy, pos);
            compared += static_cast<int>(a.size());
            if (a != b) differ++;
        }
    report("underpromotion: option off, the piece head changes no prior", compared > 0 && differ == 0,
           std::to_string(compared) + " moves in " + std::to_string(positions.size() + game_positions.size()) +
               " positions, " + std::to_string(differ) + " positions with a different prior");
    head_engine.stop();
    legacy_engine.stop();

    // 4. a network preferring the knight: the search promotes to a knight
    // (with the head and the option), else to a queen; for both colors. The
    // spike is the canonical cell a7-a8: a7a8 for White, a2a1 for Black.
    SearchConfig s;
    s.n_simulations = 64;
    s.c_puct = 1.5f;
    s.max_depth = 8;
    s.pw_c = 3.0f;
    s.pw_alpha = 0.5f;
    s.leaf_batch_size = 8;
    s.root_dirichlet_alpha = 0.0f;
    s.early_stop_enabled = false;
    const char* const SPIKE_FENS[2] = {"8/P7/8/8/8/8/7k/K7 w - - 0 1", "k7/7K/8/8/8/8/p7/8 b - - 0 1"};
    int searches = 0, wrong_moves = 0;
    std::string detail;
    for (bool with_head : {true, false}) {
        auto backend = std::make_unique<SpikePromoBackend>();
        backend->from = 48;
        backend->to = 56;
        backend->has_head = with_head;
        InferenceEngine engine(std::move(backend), 8, 0);
        engine.start();
        {
            InferenceEngineEvaluator ev(engine, 8);
            for (bool option : {true, false}) {
                movegen::set_underpromotion(option);
                for (int color = 0; color < 2; color++) {
                    ChessPosition pos;
                    pos.set_fen(SPIKE_FENS[color]);
                    MctsTree tree(7);
                    const auto r = mcts::choose_move(tree, pos, ev, s, /*explore=*/false);
                    const int want_promo = with_head && option ? PROMO_KNIGHT : PROMO_QUEEN;
                    const bool ok = r.move.fr == (color == 0 ? 6 : 1) && r.move.fc == 0 &&
                                    r.move.tr == (color == 0 ? 7 : 0) && r.move.tc == 0 && r.move.promo == want_promo;
                    searches++;
                    if (!ok) {
                        wrong_moves++;
                        detail += std::string(" head ") + (with_head ? "yes" : "no") + " option " +
                                  (option ? "on" : "off") + (color == 0 ? " White" : " Black") + ": " +
                                  opening_book::to_uci(r.move) + "/" + std::to_string(r.move.promo);
                    }
                }
            }
        }
        engine.stop();
    }
    report("underpromotion: a network preferring the knight promotes to one", wrong_moves == 0,
           std::to_string(searches) + " searches, " + std::to_string(wrong_moves) + " wrong" + detail);

    // 5. a mate only a knight promotion gives (b1=Q is stalemate): found by
    // the search and the heuristic value with the option, not without it
    const char* const KNIGHT_MATE = "8/8/8/8/7r/K1k5/1p5r/8 b - - 0 1";
    bool found_on = false, found_off = true, value_on = false, value_off = true;
    for (bool option : {true, false}) {
        movegen::set_underpromotion(option);
        ChessPosition pos;
        pos.set_fen(KNIGHT_MATE);
        MaterialEvaluator ev;
        MctsTree tree(9);
        const auto r = mcts::choose_move(tree, pos, ev, s, /*explore=*/false);
        const bool mate = r.instant_mate && r.move.fr == 1 && r.move.fc == 1 && r.move.tr == 0 && r.move.tc == 1 &&
                          r.move.promo == PROMO_KNIGHT;
        const bool value = heuristic::tactical_value(pos, /*perspective=*/-1) == 1.0f;
        if (option) {
            found_on = mate;
            value_on = value;
        } else {
            found_off = r.instant_mate;
            value_off = value;
        }
    }
    report("underpromotion: a mate by knight promotion is found", found_on && !found_off && value_on && !value_off,
           std::string("search ") + (found_on ? "b1=N#" : "missed") + " with the option, " +
               (found_off ? "a mate" : "none") + " without; heuristic value " + (value_on ? "1" : "not 1") +
               " with, " + (value_off ? "1" : "not 1") + " without");

    // 6. the heuristic's priors: queen > knight > rook > bishop > 0
    movegen::set_underpromotion(true);
    int groups = 0, misordered = 0;
    for (const auto& pos : positions) {
        std::map<uint16_t, std::array<float, 4>> by_squares;
        for (auto& [m, p] : heuristic::heuristic_policy_push(pos, /*cycle=*/1))
            if (is_promotion(pos, m)) by_squares[squares_of(move_to_index(m))][m.promo] = p;
        for (auto& [sq, p] : by_squares) {
            groups++;
            if (!(p[PROMO_QUEEN] > p[PROMO_KNIGHT] && p[PROMO_KNIGHT] > p[PROMO_ROOK] &&
                  p[PROMO_ROOK] > p[PROMO_BISHOP] && p[PROMO_BISHOP] > 0.0f))
                misordered++;
        }
    }
    report("underpromotion: heuristic priors queen > knight > rook > bishop > 0", groups > 0 && misordered == 0,
           std::to_string(groups) + " promotions, " + std::to_string(misordered) + " out of order");

    // 7. SAN names the piece: 1.e4 d5 2.exd5 c6 3.dxc6 Nf6 4.cxb7 Nbd7 5.bxa8=?
    ChessPosition pos;
    const auto history = replay({"e4", "d5", "exd5", "c6", "dxc6", "Nf6", "cxb7", "Nbd7"}, &pos);
    std::string sans;
    int named = 0;
    auto legal = pos.legal_moves();
    for (int i = 0; i < legal.count; i++) {
        const Move m = index_to_move(legal.moves[i]);
        if (m.fr != 6 || m.fc != 1 || m.tr != 7 || m.tc != 0) continue;  // b7xa8
        const std::string san = san_of(history, m);
        sans += " " + san;
        if (san == std::string("bxa8=") + "QRBN"[m.promo]) named++;  // Move::promo: queen, rook, bishop, knight
    }
    movegen::set_underpromotion(false);
    report("underpromotion: SAN names the promoted piece", named == 4, "b7xa8 as" + sans);
}

// ---------------------------------------------------------------- 20
// "f7f8n" -> Move, the piece letter read here (q r b n = 0 1 2 3, Move::promo).
Move move_of(const char* uci) {
    Move m;
    m.fc = static_cast<int8_t>(uci[0] - 'a');
    m.fr = static_cast<int8_t>(uci[1] - '1');
    m.tc = static_cast<int8_t>(uci[2] - 'a');
    m.tr = static_cast<int8_t>(uci[3] - '1');
    const char piece = uci[4];
    m.promo = piece == 'r' ? 1 : piece == 'b' ? 2 : piece == 'n' ? 3 : 0;
    return m;
}

// SpikeBackend with a promotion head that puts all its mass on one cell.
class SpikeCellBackend : public SpikeBackend {
public:
    int promo_cell = 0;
    bool forward_with_promo(const float* x, int n, float* f, float* d, float* v, float* promo) override {
        forward(x, n, f, d, v);
        for (int b = 0; b < n; b++)
            for (int c = 0; c < PROMO_HEAD_SIZE; c++)
                promo[static_cast<size_t>(b) * PROMO_HEAD_SIZE + c] = c == promo_cell ? 12.0f : 0.0f;
        return true;
    }
};

void check_promotion_targets() {
    movegen::set_underpromotion(true);

    // 1. hand-built visits; the expected cells as numbers (square = rank*8 +
    // file in the canonical frame; PP cell = (file*3 + direction)*4 + piece)
    struct Case {
        const char* fen;
        std::vector<std::pair<const char*, float>> visits;
        std::vector<std::pair<int, float>> pf, pd, pp;
    };
    const Case cases[] = {
        {"7k/5P2/6K1/8/8/8/8/8 w - - 0 1", {{"f7f8q", 0.56f}, {"f7f8n", 0.24f}, {"g6h6", 0.2f}},
         {{53, 0.8f}, {46, 0.2f}}, {{53 * 64 + 61, 1.0f}, {46 * 64 + 47, 1.0f}}, {{64, 0.7f}, {67, 0.3f}}},
        {"8/8/8/8/8/6k1/5p2/7K b - - 0 1", {{"f2f1q", 0.56f}, {"f2f1n", 0.24f}, {"g3h3", 0.2f}},
         {{53, 0.8f}, {46, 0.2f}}, {{53 * 64 + 61, 1.0f}, {46 * 64 + 47, 1.0f}}, {{64, 0.7f}, {67, 0.3f}}},
        {"n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", {{"g2h1q", 0.5f}, {"g2h1r", 0.2f}, {"g2g1n", 0.3f}},
         {{54, 1.0f}}, {{54 * 64 + 63, 0.7f}, {54 * 64 + 62, 0.3f}}, {{80, 0.5f / 0.7f}, {81, 0.2f / 0.7f}, {79, 1.0f}}},
        {"n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", {{"b7a8b", 0.25f}, {"b7a8q", 0.25f}, {"b7c8r", 0.5f}},
         {{49, 1.0f}}, {{49 * 64 + 56, 0.5f}, {49 * 64 + 58, 0.5f}}, {{12, 0.5f}, {14, 0.5f}, {21, 1.0f}}},
    };
    int hand_wrong = 0;
    std::string hand_detail;
    for (const auto& c : cases) {
        ChessPosition pos;
        pos.set_fen(c.fen);
        std::vector<std::pair<Move, float>> pi;
        for (const auto& [uci, p] : c.visits) pi.emplace_back(move_of(uci), p);
        std::vector<float> pf(64), pd(64 * 64), pp(PROMO_HEAD_SIZE);
        policy_targets::build_pf_pd(pi, pf.data(), pd.data(), /*flip=*/pos.state().side_to_move == 1);
        policy_targets::build_pp(pi, pos.state(), pp.data());
        auto differs = [](const std::vector<float>& got, const std::vector<std::pair<int, float>>& want) {
            std::vector<float> w(got.size(), 0.0f);
            for (const auto& [i, v] : want) w[static_cast<size_t>(i)] = v;
            for (size_t i = 0; i < got.size(); i++)
                if (std::fabs(got[i] - w[i]) > 1e-6f) return true;
            return false;
        };
        const bool bad = differs(pf, c.pf) || differs(pd, c.pd) || differs(pp, c.pp);
        hand_wrong += bad;
        if (bad) hand_detail += std::string(" wrong: ") + c.fen;
    }
    report("promotion targets: PF/PD/PP from hand-built visits, both colors", hand_wrong == 0,
           std::to_string(std::size(cases)) + " cases" + hand_detail);

    // 2. the cells a one-move target fills are the ones inference reads that
    // move from: the evaluator, spiked there, prefers that move
    auto backend = std::make_unique<SpikeCellBackend>();
    SpikeCellBackend* spike = backend.get();
    InferenceEngine engine(std::move(backend), /*max_batch=*/8, /*flush_us=*/0);
    engine.start();
    int tested[2] = {0, 0}, misread = 0;
    {
        InferenceEngineEvaluator evaluator(engine, 8);
        std::vector<const char*> fens(std::begin(PROMOTION_FENS), std::end(PROMOTION_FENS));
        fens.push_back("r3k2r/1P6/8/8/8/8/1p6/R3K2R b KQkq - 0 1");
        fens.push_back("8/8/8/8/8/6k1/5p2/7K b - - 0 1");
        for (const char* fen : fens) {
            ChessPosition pos;
            pos.set_fen(fen);
            auto legal = pos.legal_moves();
            for (int k = 0; k < legal.count; k++) {
                const Move m = index_to_move(legal.moves[k]);
                if (!is_promotion(pos, m)) continue;
                std::vector<float> pf(64), pd(64 * 64), pp(PROMO_HEAD_SIZE);
                policy_targets::build_pf_pd({{m, 1.0f}}, pf.data(), pd.data(), pos.state().side_to_move == 1);
                policy_targets::build_pp({{m, 1.0f}}, pos.state(), pp.data());
                spike->from = static_cast<int>(std::max_element(pf.begin(), pf.end()) - pf.begin());
                spike->to = static_cast<int>(std::max_element(pd.begin() + spike->from * 64,
                                                              pd.begin() + (spike->from + 1) * 64) -
                                             (pd.begin() + spike->from * 64));
                spike->promo_cell = static_cast<int>(std::max_element(pp.begin(), pp.end()) - pp.begin());
                MCTSNode node{};
                float v = 0.0f;
                evaluator.expand_and_evaluate(&node, pos, /*root_perspective=*/1, &v);
                int best = 0;
                for (int i = 1; i < node.num_untried; i++)
                    if (node.untried[i].prior > node.untried[best].prior) best = i;
                if (!(node.untried[best].move == m)) misread++;
                untried_pool::release(node.untried, node.capacity_untried);
                tested[pos.state().side_to_move]++;
            }
        }
    }
    engine.stop();
    report("promotion targets: the PP cell of a piece is the one inference reads",
           tested[0] > 0 && tested[1] > 0 && misread == 0,
           std::to_string(tested[0]) + " White and " + std::to_string(tested[1]) + " Black promotion moves, " +
               std::to_string(misread) + " read as another move");

    // 3. self-play from two book lines that end with a promotion to play,
    // for White (4.cxb7 Nbd7) and for Black (4...cxb2 5.Nbd2)
    const std::string path = "/tmp/behavior_checks_promo_book.txt";
    {
        std::ofstream f(path);
        f << "e2e4 d7d5 e4d5 c7c6 d5c6 g8f6 c6b7 b8d7\n"
          << "a2a3 e7e5 d2d4 e5d4 c2c3 d4c3 g1f3 c3b2 b1d2\n";
    }
    std::string err;
    const size_t loaded = opening_book::load_file(path, &err);
    SelfPlayWorker::PlayConfig cfg;
    cfg.mcts_cfg.n_simulations = 48;
    cfg.mcts_cfg.max_depth = 12;
    cfg.max_plies = 60;
    cfg.open_policy_plies = 0;
    cfg.use_opening_book = true;
    cfg.book_prob = 1.0f;
    cfg.book_plies = 40;
    cfg.quickdraw_halfmoves = 0;
    cfg.skip_late_shuffle_threshold = 1000;
    SelfPlayWorker::PlayConfig cfg_cut = cfg;
    cfg.max_samples_per_game = 100000;
    cfg_cut.max_samples_per_game = 24;
    MaterialEvaluator ev_full, ev_cut;
    SelfPlayWorker full(ev_full, /*tree_rng_seed=*/83), cut(ev_cut, /*tree_rng_seed=*/83);
    constexpr size_t F = feature::FEATURE_SIZE;
    int samples = 0, promo_samples[2] = {0, 0}, bad_rows = 0, bad_size = 0, bad_book = 0, lines_seen[2] = {0, 0};
    int cut_games = 0, kept = 0, unmatched = 0, wrong_pp = 0, kept_promo = 0;
    // rows of sample i: non-zero (and summing to 1) exactly where the side to
    // move has a pawn on the 7th rank whose move to that square has mass
    auto row_errors = [&](const dataset_writer::GameArrays& A, int i, int* promo_rows) {
        int errors = 0;
        const float* x = &A.X[static_cast<size_t>(i) * F];
        const float* pp = &A.PP[static_cast<size_t>(i) * PROMO_HEAD_SIZE];
        for (int file = 0; file < 8; file++)
            for (int dir = 0; dir < 3; dir++) {
                const float* r = pp + (file * 3 + dir) * 4;
                const float sum = r[0] + r[1] + r[2] + r[3];
                const int to_file = file + dir - 1, from = 48 + file;
                bool promotion = false;
                if (to_file >= 0 && to_file < 8) {
                    const bool pawn = x[(feature::OFF_CURRENT + 0) * 64 + from] > 0.5f;
                    const float mass = A.PF[static_cast<size_t>(i) * 64 + from] *
                                       A.PD[static_cast<size_t>(i) * 4096 + static_cast<size_t>(from) * 64 + 56 + to_file];
                    promotion = pawn && mass > 1e-9f;
                }
                if (promotion ? std::fabs(sum - 1.0f) > 1e-5f : sum != 0.0f) errors++;
                *promo_rows += promotion;
            }
        return errors;
    };
    for (int g = 0; g < 10; g++) {
        auto a = full.play_one_game(cfg, 9900 + g);
        auto b = cut.play_one_game(cfg_cut, 9900 + g);
        const auto& A = a.arrays;
        if (A.PP.size() != static_cast<size_t>(A.n) * PROMO_HEAD_SIZE ||
            b.arrays.PP.size() != static_cast<size_t>(b.arrays.n) * PROMO_HEAD_SIZE) {
            bad_size++;
            continue;
        }
        const int line_len = a.book_exit;  // the whole line: book_min_plies is -1
        if (line_len == 8 || line_len == 9) lines_seen[line_len - 8]++;
        for (int i = 0; i < A.n; i++) {
            int promo_rows = 0;
            bad_rows += row_errors(A, i, &promo_rows);
            samples++;
            const bool white = A.X[static_cast<size_t>(i) * F + (feature::OFF_CURRENT + 12) * 64] > 0.5f;
            if (promo_rows > 0) promo_samples[white ? 0 : 1]++;
            // the book plies have no promotion; the first searched one does, on the b-file
            if (i < line_len && promo_rows > 0) bad_book++;
            if (i == line_len) {
                int other = 0, b_file = 0;
                for (int c = 0; c < PROMO_HEAD_SIZE; c++)
                    if (A.PP[static_cast<size_t>(i) * PROMO_HEAD_SIZE + c] != 0.0f) (c / 4 >= 3 && c / 4 <= 5 ? b_file : other)++;
                if (other > 0 || b_file == 0) bad_book++;
            }
        }
        // sub-sampled: each kept sample carries its own position's PP
        if (b.arrays.n == A.n) continue;
        cut_games++;
        int from = 0;
        for (int j = 0; j < b.arrays.n; j++) {
            const float* xb = &b.arrays.X[static_cast<size_t>(j) * F];
            int i = from;
            while (i < A.n && !std::equal(xb, xb + F, &A.X[static_cast<size_t>(i) * F])) i++;
            kept++;
            if (i == A.n) { unmatched++; continue; }
            const float* pa = &A.PP[static_cast<size_t>(i) * PROMO_HEAD_SIZE];
            const float* pb = &b.arrays.PP[static_cast<size_t>(j) * PROMO_HEAD_SIZE];
            if (!std::equal(pa, pa + PROMO_HEAD_SIZE, pb)) wrong_pp++;
            if (std::any_of(pa, pa + PROMO_HEAD_SIZE, [](float v) { return v != 0.0f; })) kept_promo++;
            from = i + 1;
        }
    }
    // policy-only plies with the heuristic evaluator: the distribution is
    // known, so the sample after the book is worked out here, label
    // smoothing included (PP from the same distribution as PF/PD)
    SelfPlayWorker::PlayConfig cfg_policy = cfg;
    cfg_policy.open_policy_plies = cfg.max_plies;
    HeuristicEvaluator heuristic_ev(/*cycle=*/1);
    SelfPlayWorker policy_worker(heuristic_ev, /*tree_rng_seed=*/89);
    int policy_games[2] = {0, 0}, policy_wrong = 0;
    for (int g = 0; g < 8; g++) {
        auto out = policy_worker.play_one_game(cfg_policy, 9950 + g);
        const int line_len = out.book_exit;
        if ((line_len != 8 && line_len != 9) || out.arrays.n <= line_len ||
            out.arrays.PP.size() != static_cast<size_t>(out.arrays.n) * PROMO_HEAD_SIZE) {
            policy_wrong++;
            continue;
        }
        policy_games[line_len - 8]++;
        ChessPosition pos;
        pos.reset();
        for (int i = 0; i < line_len; i++) pos.push(out.moves[static_cast<size_t>(i)]);
        MCTSNode node{};
        heuristic_ev.expand(&node, pos);
        std::vector<std::pair<Move, float>> pi;
        for (int i = 0; i < node.num_untried; i++) pi.emplace_back(node.untried[i].move, node.untried[i].prior);
        untried_pool::release(node.untried, node.capacity_untried);
        policy_targets::apply_label_smoothing(&pi, cfg_policy.policy_smooth_eps);
        std::vector<float> pf(64), pd(64 * 64), pp(PROMO_HEAD_SIZE);
        policy_targets::build_pf_pd(pi, pf.data(), pd.data(), pos.state().side_to_move == 1);
        policy_targets::build_pp(pi, pos.state(), pp.data());
        const size_t i = static_cast<size_t>(line_len);
        auto near = [](const float* a, const float* b, size_t len) {
            for (size_t k = 0; k < len; k++)
                if (std::fabs(a[k] - b[k]) > 1e-7f) return false;
            return true;
        };
        if (!near(pf.data(), &out.arrays.PF[i * 64], 64) || !near(pd.data(), &out.arrays.PD[i * 4096], 4096) ||
            !near(pp.data(), &out.arrays.PP[i * PROMO_HEAD_SIZE], PROMO_HEAD_SIZE))
            policy_wrong++;
    }
    report("promotion targets: PP from the same distribution as PF/PD",
           policy_wrong == 0 && policy_games[0] > 0 && policy_games[1] > 0,
           std::to_string(policy_games[0] + policy_games[1]) + " policy-only games out of the book (" +
               std::to_string(policy_games[0]) + " White, " + std::to_string(policy_games[1]) + " Black to promote), " +
               std::to_string(policy_wrong) + " with another sample");

    // without the option: no PP
    movegen::set_underpromotion(false);
    const bool off_empty = full.play_one_game(cfg, 9999).arrays.PP.empty();
    opening_book::use_builtin_lines();
    std::remove(path.c_str());
    const bool ok = loaded == 2 && bad_size == 0 && bad_rows == 0 && bad_book == 0 && lines_seen[0] > 0 &&
                    lines_seen[1] > 0 && promo_samples[0] > 0 && promo_samples[1] > 0 && cut_games > 0 &&
                    unmatched == 0 && wrong_pp == 0 && kept_promo > 0 && off_empty;
    report("promotion targets: self-play PP rows exactly at the promotions", ok,
           std::to_string(samples) + " samples (" + std::to_string(promo_samples[0]) + " White and " +
               std::to_string(promo_samples[1]) + " Black with a promotion), " + std::to_string(bad_rows) +
               " wrong rows, " + std::to_string(bad_book) + " wrong around the book exit (lines " +
               std::to_string(lines_seen[0]) + "/" + std::to_string(lines_seen[1]) + "); sub-sampled " +
               std::to_string(cut_games) + " games, " + std::to_string(kept) + " kept (" + std::to_string(kept_promo) +
               " with a promotion), " + std::to_string(unmatched) + " not found, " + std::to_string(wrong_pp) +
               " with another PP; no PP without the option: " + (off_empty ? "yes" : "NO"));
}

// ---------------------------------------------------------------- 21
void check_promotion_notation() {
    struct Case {
        std::vector<std::string> line;
        const char* book;  // the same line in UCI
        std::vector<std::string> san, uci;
    };
    // a pawn on b7 (White) or b2 (Black) with a piece to take on each side
    const Case cases[2] = {
        {{"e4", "d5", "exd5", "c6", "dxc6", "Nf6", "cxb7", "Nbd7"},
         "e2e4 d7d5 e4d5 c7c6 d5c6 g8f6 c6b7 b8d7",
         {"bxa8=Q", "bxa8=R", "bxa8=B", "bxa8=N", "b8=Q", "b8=R", "b8=B", "b8=N",
          "bxc8=Q", "bxc8=R", "bxc8=B", "bxc8=N"},
         {"b7a8q", "b7a8r", "b7a8b", "b7a8n", "b7b8q", "b7b8r", "b7b8b", "b7b8n",
          "b7c8q", "b7c8r", "b7c8b", "b7c8n"}},
        {{"a3", "e5", "d4", "exd4", "c3", "dxc3", "Nf3", "cxb2", "Nbd2"},
         "a2a3 e7e5 d2d4 e5d4 c2c3 d4c3 g1f3 c3b2 b1d2",
         {"bxa1=Q", "bxa1=R", "bxa1=B", "bxa1=N", "b1=Q", "b1=R", "b1=B", "b1=N",
          "bxc1=Q", "bxc1=R", "bxc1=B", "bxc1=N"},
         {"b2a1q", "b2a1r", "b2a1b", "b2a1n", "b2b1q", "b2b1r", "b2b1b", "b2b1n",
          "b2c1q", "b2c1r", "b2c1b", "b2c1n"}},
    };
    const std::string path = "/tmp/behavior_checks_promo_line.txt";
    auto load_line = [&](const std::string& text, std::string* err) {
        {
            std::ofstream f(path);
            f << text << "\n";
        }
        const size_t n = opening_book::load_file(path, err);
        std::remove(path.c_str());
        return n;
    };
    auto joined = [](const std::vector<std::string>& v) {
        std::string s;
        for (const auto& t : v) s += t + " ";
        return s;
    };
    movegen::set_underpromotion(true);
    int moves = 0, wrong_lists = 0, bad_san = 0, bad_uci = 0, bad_book = 0;
    for (const auto& c : cases) {
        ChessPosition pos;
        const auto history = replay(c.line, &pos);
        auto legal = pos.legal_moves();
        std::set<std::string> sans, ucis;
        for (int i = 0; i < legal.count; i++) {
            const Move m = index_to_move(legal.moves[i]);
            if (!is_promotion(pos, m)) continue;
            moves++;
            const std::string s = san_of(history, m), u = UciMatchWorker::uci_text(pos, m);
            sans.insert(s);
            ucis.insert(u);
            std::vector<Move> back;
            if (!opening_book::parse_san_line(joined(c.line) + s, &back) || !(back.back() == m)) bad_san++;
            Move um;
            if (!UciMatchWorker::parse_uci_move(u, &um) || !(um == m) || !UciMatchWorker::is_legal(pos, um)) bad_uci++;
            std::string err;
            if (load_line(std::string(c.book) + " " + u, &err) != 1 || !(opening_book::lines()[0].back() == m))
                bad_book++;
        }
        wrong_lists += sans != std::set<std::string>(c.san.begin(), c.san.end());
        wrong_lists += ucis != std::set<std::string>(c.uci.begin(), c.uci.end());
    }
    opening_book::use_builtin_lines();
    report("promotion notation: SAN, UCI and book lines name the piece, both colors",
           moves == 24 && wrong_lists == 0 && bad_san == 0 && bad_uci == 0 && bad_book == 0,
           std::to_string(moves) + " promotions, " + std::to_string(wrong_lists) + " lists not as written, " +
               "read back wrong: SAN " + std::to_string(bad_san) + ", UCI " + std::to_string(bad_uci) + ", book " +
               std::to_string(bad_book));

    // without the option
    movegen::set_underpromotion(false);
    ChessPosition pos;
    const auto history = replay(cases[0].line, &pos);
    std::vector<Move> back;
    const bool san_refused = !opening_book::parse_san_line(joined(cases[0].line) + "bxa8=Q", &back);
    Move um;
    const bool uci_queen = UciMatchWorker::parse_uci_move("b7a8n", &um) && um.promo == PROMO_QUEEN &&
                           UciMatchWorker::is_legal(pos, um) && UciMatchWorker::uci_text(pos, um) == "b7a8q";
    std::string err;
    const bool book_refused = load_line(std::string(cases[0].book) + " b7a8n", &err) == 0;
    opening_book::use_builtin_lines();
    report("promotion notation: without the option, refused or a queen", san_refused && uci_queen && book_refused,
           std::string("SAN promotion refused ") + (san_refused ? "yes" : "NO") + ", UCI b7a8n read as b7a8q " +
               (uci_queen ? "yes" : "NO") + ", book line with b7a8n refused " + (book_refused ? "yes" : "NO"));
}

// ---------------------------------------------------------------- 22
void check_tablebase_underpromotion() {
    std::string path;
    if (const char* env = std::getenv("PLAZ_SYZYGY")) path = env;
    if (path.empty()) {
        const char* home = std::getenv("HOME");
        const std::string guess = std::string(home ? home : "") + "/syzygy/3-4-5";
        if (std::filesystem::exists(guess)) path = guess;
    }
    if (path.empty() || !syzygy::init(path)) {
        report("tablebases: positions only an underpromotion wins", true, "skipped: no tablebases");
        return;
    }
    struct Case {
        const char* fen;
        std::vector<std::string> best;  // the moves that keep the best result, from the scan
    };
    const Case cases[] = {
        {"8/6P1/7k/8/6K1/8/8/8 w - - 0 1", {"g7g8r"}},          // g8=Q is stalemate
        {"8/1q1P1k2/8/2P5/8/8/8/6K1 w - - 0 1", {"d7d8n"}},     // d8=N+ forks king and queen
        {"8/2P1k3/3q4/8/7K/8/6R1/8 w - - 0 1", {"c7c8n"}},      // c8=N+ as well
        {"8/8/8/8/k7/8/K1p5/8 b - - 0 1", {"c2c1r"}},           // c1=Q is stalemate
        {"8/5r2/4k3/8/8/1K6/p1Q5/8 b - - 0 1", {"a2a1n"}},      // a1=N+ forks king and queen
        {"8/2k1P3/8/4K3/8/8/3r4/8 w - - 0 1", {"e7e8n"}},       // a draw: e8=Q loses, e8=N holds
    };
    int positions = 0, colors[2] = {0, 0}, wrong_tables = 0, wrong_policy = 0, queen_off = 0;
    std::string detail;
    for (const auto& c : cases) {
        movegen::set_underpromotion(true);
        ChessPosition pos;
        pos.set_fen(c.fen);
        positions++;
        colors[pos.state().side_to_move]++;
        // the tables: the best result is reached only by the expected moves
        std::vector<syzygy::RootMoveResult> moves;
        std::set<std::string> best_moves, want(c.best.begin(), c.best.end());
        if (syzygy::root_moves(pos.state(), &moves)) {
            syzygy::Wdl best = syzygy::Wdl::Fail;
            for (const auto& r : moves) best = std::max(best, r.wdl);
            for (const auto& r : moves)
                if (r.wdl == best) {
                    Move m;
                    m.fr = static_cast<int8_t>(r.move.from / 8);
                    m.fc = static_cast<int8_t>(r.move.from % 8);
                    m.tr = static_cast<int8_t>(r.move.to / 8);
                    m.tc = static_cast<int8_t>(r.move.to % 8);
                    m.promo = static_cast<uint8_t>(r.move.promo);
                    best_moves.insert(UciMatchWorker::uci_text(pos, m));
                }
        }
        if (best_moves != want) {
            wrong_tables++;
            detail += std::string(" tables ") + c.fen;
        }
        // the DTZ policy (the rescoring's): only the underpromotion
        auto policy = [&](std::vector<std::pair<Move, float>>* pi) {
            std::vector<syzygy::RootMove> opt;
            syzygy::Wdl wdl;
            int dtz = 0;
            auto legal = pos.legal_moves();
            std::vector<Move> legal_vec;
            for (int i = 0; i < legal.count; i++) legal_vec.push_back(index_to_move(legal.moves[i]));
            return syzygy::root_optimal(pos.state(), &opt, &wdl, &dtz) && syzygy::optimal_policy(opt, legal_vec, pi) > 0;
        };
        std::vector<std::pair<Move, float>> pi;
        bool ok = policy(&pi);
        for (const auto& [m, p] : pi) ok = ok && m.promo != PROMO_QUEEN && want.count(UciMatchWorker::uci_text(pos, m));
        if (!ok) {
            wrong_policy++;
            detail += std::string(" policy ") + c.fen;
        }
        // without the option the engine has only the queen: it takes the
        // underpromotion's place on the same squares
        movegen::set_underpromotion(false);
        pi.clear();
        bool queen = policy(&pi);
        for (const auto& [m, p] : pi)
            queen = queen && m.promo == PROMO_QUEEN &&
                    UciMatchWorker::uci_text(pos, m).substr(0, 4) == c.best[0].substr(0, 4);
        queen_off += queen;
    }
    // ties: where the queen and another piece both win as fast (here both
    // mate at once), the tables rate them alike and the policy keeps the queen
    const char* const TIES[] = {"7k/5P2/6K1/8/8/8/8/8 w - - 0 1", "8/8/8/8/8/6k1/5p2/7K b - - 0 1"};
    int ties = 0, tie_wrong = 0;
    std::string tie_detail;
    movegen::set_underpromotion(true);
    for (const char* fen : TIES) {
        ChessPosition pos;
        pos.set_fen(fen);
        std::vector<syzygy::RootMove> opt;
        syzygy::Wdl wdl;
        int dtz = 0;
        bool queen = false, under = false;
        if (syzygy::root_optimal(pos.state(), &opt, &wdl, &dtz))
            for (const auto& r : opt) {
                const bool promotion = std::abs(get_piece_at(pos.state(), r.from)) == 1 && (r.to / 8 == 0 || r.to / 8 == 7);
                queen = queen || (promotion && r.promo == PROMO_QUEEN);
                under = under || r.promo != PROMO_QUEEN;
            }
        auto legal = pos.legal_moves();
        std::vector<Move> legal_vec;
        for (int i = 0; i < legal.count; i++) legal_vec.push_back(index_to_move(legal.moves[i]));
        std::vector<std::pair<Move, float>> pi;
        bool ok = queen && under && syzygy::optimal_policy(opt, legal_vec, &pi) > 0;
        std::string kept;
        for (const auto& [m, p] : pi) {
            ok = ok && m.promo == PROMO_QUEEN;
            kept += " " + UciMatchWorker::uci_text(pos, m);
        }
        ties++;
        tie_wrong += !ok;
        tie_detail += std::string(" ") + (pos.state().side_to_move == 0 ? "White" : "Black") + ":" + kept;
    }
    movegen::set_underpromotion(false);
    syzygy::shutdown();
    report("tablebases: positions only an underpromotion wins",
           wrong_tables == 0 && wrong_policy == 0 && colors[0] > 0 && colors[1] > 0,
           std::to_string(positions) + " positions (" + std::to_string(colors[0]) + " White, " +
               std::to_string(colors[1]) + " Black to move), wrong: tables " + std::to_string(wrong_tables) +
               ", DTZ policy " + std::to_string(wrong_policy) + detail + "; without the option the queen in " +
               std::to_string(queen_off) + "/" + std::to_string(positions));
    report("tablebases: when the queen wins as fast, the DTZ policy keeps the queen", tie_wrong == 0,
           std::to_string(ties) + " positions with queen and rook mating at once, kept:" + tie_detail);
}

}  // namespace

int main() {
    init_engine_tables();
    check_canonical_mirror();
    check_targets_vs_inference();
    check_labels(false);
    check_labels(true);
    check_arena_attribution(false);
    check_arena_attribution(true);
    check_opening_book();
    check_pgn_result();
    check_widening_order();
    check_resign_floors(false);
    check_resign_floors(true);
    check_nonfinite_outputs();
    check_temperature_zero();
    check_arena_tree_reuse();
    check_dirichlet_noise();
    check_search_q_targets();
    check_search_q_subsampled();
    check_repetition_draw();
    check_book_file();
    check_uci_match();
    check_inference_stall();
    check_underpromotion();
    check_underpromotion_search();
    check_promotion_targets();
    check_promotion_notation();
    check_tablebase_underpromotion();
    std::printf(g_all_ok ? "\nAll behavior checks passed.\n" : "\nSOME BEHAVIOR CHECKS FAILED.\n");
    return g_all_ok ? 0 : 1;
}
