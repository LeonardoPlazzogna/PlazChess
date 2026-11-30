#include "uci_match.hpp"

#include <cstdlib>
#include <cstring>

#include "mcts_search.hpp"
#include "movegen.hpp"
#include "opening_book.hpp"
#include "syzygy.hpp"

UciMatchWorker::UciMatchWorker(IEvaluator& eval, UciEngine& engine, uint64_t tree_rng_seed)
    : eval_(eval), engine_(engine), tree_(tree_rng_seed) {}

std::string UciMatchWorker::uci_text(const ChessPosition& pos, const Move& m) {
    std::string s = opening_book::to_uci(m);
    auto board = pos.board();
    const int piece = board[m.fr][m.fc];
    if (std::abs(piece) == 1 && (m.tr == 7 || m.tr == 0)) s += "qrbn"[m.promo & 3];
    return s;
}

bool UciMatchWorker::is_legal(const ChessPosition& pos, const Move& m) {
    auto legal = pos.legal_moves();
    const uint16_t idx = move_to_index(m);
    for (int i = 0; i < legal.count; i++)
        if (legal.moves[i] == idx) return true;
    return false;
}

bool UciMatchWorker::parse_uci_move(const std::string& s, Move* m) {
    if (s.size() < 4 || s[0] < 'a' || s[0] > 'h' || s[2] < 'a' || s[2] > 'h' || s[1] < '1' || s[1] > '8' ||
        s[3] < '1' || s[3] > '8')
        return false;
    m->fc = static_cast<int8_t>(s[0] - 'a');
    m->fr = static_cast<int8_t>(s[1] - '1');
    m->tc = static_cast<int8_t>(s[2] - 'a');
    m->tr = static_cast<int8_t>(s[3] - '1');
    m->promo = 0;
    if (movegen::underpromotion() && s.size() >= 5) {
        const char* piece = std::strchr("qrbn", s[4]);
        if (piece == nullptr || s[4] == '\0') return false;
        m->promo = static_cast<uint8_t>(piece - "qrbn");
    }
    return true;
}

UciMatchWorker::Outcome UciMatchWorker::play_one_game(const Config& cfg, const std::vector<Move>& opening,
                                                      bool net_white) {
    Outcome out;
    game_rules::GameState game;
    game.reset();
    tree_.reset_for_new_game();
    std::vector<std::string> uci_moves;
    std::string err;
    if (!engine_.new_game(&err)) {
        out.error = true;
        out.error_text = err;
        return out;
    }

    using T = game_rules::Termination;
    T term = T::None;
    int tb_winner = 0;  // white/black terms (+1/-1/0)
    // Plays mv in the game; true when the game is over.
    auto play = [&](const Move& mv) {
        uci_moves.push_back(uci_text(game.position(), mv));
        out.moves.push_back(mv);
        auto st = game.step(mv);
        if (st.done) {
            term = st.termination;
            return true;
        }
        int w;
        if (cfg.use_syzygy && syzygy::adjudicate(game.position(), &w)) {
            term = T::Tablebase;
            tb_winner = w;
            return true;
        }
        return false;
    };

    bool over = false;
    for (const Move& mv : opening) {
        if (!is_legal(game.position(), mv)) {
            out.error = true;
            out.error_text = "illegal opening move " + opening_book::to_uci(mv);
            return out;
        }
        tree_.advance_root(mv);
        if ((over = play(mv))) break;
    }

    int ply = static_cast<int>(out.moves.size());
    for (; !over && ply < cfg.max_plies; ply++) {
        ChessPosition& pos = game.position();
        if (pos.done()) break;
        const bool net_turn = (pos.current_player() == 1) == net_white;
        Move mv;
        if (net_turn) {
            // choose_move advances the tree to its own move.
            mv = mcts::choose_move(tree_, pos, eval_, cfg.search, /*explore=*/false, &game.position_counts()).move;
        } else {
            std::string reply;
            if (!engine_.best_move(uci_moves, cfg.go_args, &reply, &err)) {
                out.error = true;
                out.error_text = err;
                return out;
            }
            if (!parse_uci_move(reply, &mv) || !is_legal(pos, mv)) {
                out.error = true;
                out.error_text = "illegal engine move " + reply;
                return out;
            }
            if (reply.size() >= 5 && reply[4] != 'q') out.underpromotions++;
            tree_.advance_root(mv);  // the network's tree follows the reply
        }
        over = play(mv);
    }
    if (term == T::None && ply >= cfg.max_plies) term = T::PlyLimit;

    out.termination = term;
    if (term == T::Checkmate) {
        const int winner_side = -game.position().current_player();  // the side to move is mated
        out.result = (winner_side == 1) == net_white ? 1 : -1;
    } else if (term == T::Tablebase) {
        out.result = tb_winner == 0 ? 0 : ((tb_winner == 1) == net_white ? 1 : -1);
    } else {
        out.result = 0;  // stalemate, repetition, 50 moves, ply limit
    }
    return out;
}
