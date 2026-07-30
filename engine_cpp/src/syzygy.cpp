#include "syzygy.hpp"
#include "chess_position.hpp"
#include <bit>

// Fathom: included as C. Its API (tb_init/tb_probe_wdl/TB_LARGEST/tb_free) is
// documented and stable. Compiled only with WITH_SYZYGY; without it, the stub
// branch below is used. The SHAPE of the calls and the mapping are verified
// by tools/syzygy_selfcheck.cpp, which needs no tables; the real probe must
// be validated with the tables downloaded (see third_party/fathom/).
#ifdef WITH_SYZYGY
extern "C" {
#include "tbprobe.h"
}
#endif

namespace syzygy {

// --- Pure functions -----------------------------------------------------------

int piece_count(const BoardState& st) {
    return std::popcount(st.colors[0] | st.colors[1]);
}

bool probe_shape_ok(const BoardState& st) {
    return st.castling == 0;  // Syzygy WDL: no castling rights
}

int wdl_to_winner(Wdl w, int stm_player) {
    switch (w) {
        case Wdl::Win:  return stm_player;    // the side to move wins
        case Wdl::Loss: return -stm_player;   // the side to move loses
        // Draw + the two "50-move" cases (cursed/blessed) -> draw under the rules.
        case Wdl::Draw:
        case Wdl::CursedWin:
        case Wdl::BlessedLoss:
        case Wdl::Fail:
        default: return 0;
    }
}

// Pure function: optimal moves (squares) -> uniform distribution over the
// legal moves that match by (from,to). Ignores the promotion piece.
int optimal_policy(const std::vector<RootMove>& opt, const std::vector<Move>& legal,
                   std::vector<std::pair<Move, float>>* out) {
    if (out) out->clear();
    std::vector<Move> matched;
    for (const Move& m : legal) {
        const int from = m.fr * 8 + m.fc;
        const int to = m.tr * 8 + m.tc;
        for (const RootMove& r : opt) {
            if (r.from == from && r.to == to) {
                matched.push_back(m);
                break;
            }
        }
    }
    if (matched.empty()) return 0;
    const float w = 1.0f / static_cast<float>(matched.size());
    if (out) {
        out->reserve(matched.size());
        for (const Move& m : matched) out->emplace_back(m, w);
    }
    return static_cast<int>(matched.size());
}

// --- Fathom backend ----------------------------------------------------------

#ifdef WITH_SYZYGY

// Extracts the 6 per-type bitboards + colors from BoardState into Fathom's layout.
struct FathomBoards {
    Bitboard white, black, kings, queens, rooks, bishops, knights, pawns;
    unsigned ep;
    bool turn;
};
static FathomBoards to_fathom(const BoardState& st) {
    FathomBoards b;
    b.white   = st.colors[0];
    b.black   = st.colors[1];
    b.kings   = st.pieces[5]  | st.pieces[11];
    b.queens  = st.pieces[4]  | st.pieces[10];
    b.rooks   = st.pieces[3]  | st.pieces[9];
    b.bishops = st.pieces[2]  | st.pieces[8];
    b.knights = st.pieces[1]  | st.pieces[7];
    b.pawns   = st.pieces[0]  | st.pieces[6];
    b.ep      = (st.ep_square >= 0) ? static_cast<unsigned>(st.ep_square) : 0u;
    b.turn    = (st.side_to_move == 0);  // true = White to move
    return b;
}

static Wdl wdl_from_tb(unsigned v) {
    switch (v) {
        case TB_LOSS:         return Wdl::Loss;
        case TB_BLESSED_LOSS: return Wdl::BlessedLoss;
        case TB_DRAW:         return Wdl::Draw;
        case TB_CURSED_WIN:   return Wdl::CursedWin;
        case TB_WIN:          return Wdl::Win;
        default:              return Wdl::Fail;
    }
}

bool init(const std::string& path) {
    if (path.empty()) return false;
    if (!tb_init(path.c_str())) return false;
    return TB_LARGEST > 0;
}

void shutdown() { tb_free(); }

int max_pieces() { return static_cast<int>(TB_LARGEST); }

Wdl probe_wdl(const BoardState& st) {
    if (TB_LARGEST == 0) return Wdl::Fail;
    if (!probe_shape_ok(st)) return Wdl::Fail;
    if (piece_count(st) > static_cast<int>(TB_LARGEST)) return Wdl::Fail;

    // BoardState -> bitboard in Fathom's layout (a1=0, standard).
    const FathomBoards b = to_fathom(st);
    const unsigned res = tb_probe_wdl(b.white, b.black, b.kings, b.queens, b.rooks,
                                      b.bishops, b.knights, b.pawns, b.ep, b.turn);
    if (res == TB_RESULT_FAILED) return Wdl::Fail;
    return wdl_from_tb(res);
}

bool root_optimal(const BoardState& st, std::vector<RootMove>* out, Wdl* wdl_out, int* dtz_out) {
    if (TB_LARGEST == 0) return false;
    if (!probe_shape_ok(st)) return false;
    if (piece_count(st) > static_cast<int>(TB_LARGEST)) return false;

    const FathomBoards b = to_fathom(st);
    unsigned results[TB_MAX_MOVES];
    // rule50 = halfmove_clock (the root probe DOES honor the 50-move rule,
    // unlike the WDL probe). castling = 0 (guaranteed by probe_shape_ok).
    const unsigned best = tb_probe_root(b.white, b.black, b.kings, b.queens, b.rooks,
                                        b.bishops, b.knights, b.pawns,
                                        static_cast<unsigned>(st.halfmove_clock), 0u, b.ep, b.turn,
                                        results);
    if (best == TB_RESULT_FAILED) return false;
    // Position already terminal (no moves): no policy to extract.
    if (best == TB_RESULT_CHECKMATE || best == TB_RESULT_STALEMATE) return false;

    const unsigned best_wdl = TB_GET_WDL(best);
    const unsigned best_dtz = TB_GET_DTZ(best);
    if (wdl_out) *wdl_out = wdl_from_tb(best_wdl);
    if (dtz_out) *dtz_out = static_cast<int>(best_dtz);

    if (out) {
        out->clear();
        // OPTIMAL set = moves with the same (WDL, DTZ) as the recommended one:
        // same result quality AND same conversion/resistance speed.
        for (int i = 0; results[i] != TB_RESULT_FAILED; i++) {
            const unsigned r = results[i];
            if (TB_GET_WDL(r) == best_wdl && TB_GET_DTZ(r) == best_dtz) {
                out->push_back(RootMove{static_cast<int>(TB_GET_FROM(r)), static_cast<int>(TB_GET_TO(r))});
            }
        }
    }
    return true;
}

#else  // --- without WITH_SYZYGY: inert stubs ------------------------------------

bool init(const std::string&) { return false; }
void shutdown() {}
int max_pieces() { return 0; }
Wdl probe_wdl(const BoardState&) { return Wdl::Fail; }
bool root_optimal(const BoardState&, std::vector<RootMove>*, Wdl*, int*) { return false; }

#endif

bool adjudicate(const ChessPosition& pos, int* winner) {
    const Wdl w = probe_wdl(pos.state());
    if (w == Wdl::Fail) return false;
    if (winner) *winner = wdl_to_winner(w, pos.current_player());
    return true;
}

}  // namespace syzygy
