#include "chess_position.hpp"
#include "zobrist.hpp"
#include "bits.hpp"
#include <cstdlib>

void ChessPosition::reset() {
    BoardState& st = current_;
    for (int i = 0; i < 12; i++) st.pieces[i] = 0;
    st.colors[0] = st.colors[1] = 0;

    // Same initial layout as _reset_board in the C prototype.
    st.pieces[0] = 0x000000000000FF00ULL;  // white pawns
    st.pieces[3] = 0x0000000000000081ULL;  // white rooks
    st.pieces[1] = 0x0000000000000042ULL;  // white knights
    st.pieces[2] = 0x0000000000000024ULL;  // white bishops
    st.pieces[4] = 0x0000000000000008ULL;  // white queen
    st.pieces[5] = 0x0000000000000010ULL;  // white king
    st.pieces[6] = 0x00FF000000000000ULL;  // black pawns
    st.pieces[9] = 0x8100000000000000ULL;  // black rooks
    st.pieces[7] = 0x4200000000000000ULL;  // black knights
    st.pieces[8] = 0x2400000000000000ULL;  // black bishops
    st.pieces[10] = 0x0800000000000000ULL; // black queen
    st.pieces[11] = 0x1000000000000000ULL; // black king

    for (int i = 0; i < 6; i++) st.colors[0] |= st.pieces[i];
    for (int i = 6; i < 12; i++) st.colors[1] |= st.pieces[i];

    st.side_to_move = 0;
    st.ep_square = -1;
    st.castling = 0xF;
    st.halfmove_clock = 0;
    st.fullmove_number = 1;
    st.zkey = zobrist::compute_zkey(st);

    history_ptr_ = 0;
    // Doesn't clear history_: the already-allocated slots stay valid and get
    // overwritten by the next push(), avoiding reallocations on every new
    // game played by this same ChessPosition (reused for the whole
    // lifetime of the thread/worker).
    if (history_.empty()) history_.reserve(1024);
}

void ChessPosition::push(const Move& m) {
    // FIXED BUG: with the previous fixed-size array (MAX_HISTORY), exceeding
    // the limit meant push() would still apply the move to current_ WITHOUT
    // saving the corresponding snapshot, while the following pop() would
    // still decrement history_ptr_ and restore from a non-corresponding slot
    // — silent position corruption (no crash, no assert). Unreachable with
    // the current configs (max_plies/quickdraw_halfmoves << MAX_HISTORY), but
    // not impossible in principle (they're CLI parameters, not constants).
    // The dynamic vector removes the limit at the root.
    if (history_ptr_ == static_cast<int>(history_.size()))
        history_.push_back(current_);
    else
        history_[history_ptr_] = current_;
    history_ptr_++;

    BoardState& st = current_;
    int fr = m.fr, fc = m.fc, tr = m.tr, tc = m.tc;
    int side = st.side_to_move, fs = fr * 8 + fc, ts = tr * 8 + tc;
    int p = get_piece_at(st, fs), cap = get_piece_at(st, ts);
    int pidx = (std::abs(p) - 1) + (p > 0 ? 0 : 6);
    int old_c = st.castling, old_ep = st.ep_square;

    st.zkey ^= zobrist::Z_CASTLING[old_c];
    st.zkey ^= (old_ep != -1) ? zobrist::Z_EP[old_ep] : zobrist::Z_EP[64];

    st.zkey ^= zobrist::Z_PIECES[pidx][fs];
    clear_bit(&st.pieces[pidx], fs);
    clear_bit(&st.colors[side], fs);

    if (cap) {
        int cidx = (std::abs(cap) - 1) + (cap > 0 ? 0 : 6);
        clear_bit(&st.pieces[cidx], ts);
        clear_bit(&st.colors[1 - side], ts);
        st.zkey ^= zobrist::Z_PIECES[cidx][ts];
        st.halfmove_clock = 0;
    } else if (std::abs(p) == 1) {
        st.halfmove_clock = 0;
    } else {
        st.halfmove_clock++;
    }

    // En passant capture
    if (std::abs(p) == 1 && ts == old_ep && !cap && fc != tc) {
        int cs = (side == 0) ? ts - 8 : ts + 8;
        int ecidx = side == 0 ? 6 : 0;
        clear_bit(&st.pieces[ecidx], cs);
        clear_bit(&st.colors[1 - side], cs);
        st.zkey ^= zobrist::Z_PIECES[ecidx][cs];
        st.halfmove_clock = 0;
    }

    // Castling rights: king or rook moved/captured
    if (std::abs(p) == 6) st.castling &= ~(side == 0 ? 12 : 3);
    if (std::abs(p) == 4) {
        if (fs == 0) st.castling &= ~4;
        if (fs == 7) st.castling &= ~8;
        if (fs == 56) st.castling &= ~1;
        if (fs == 63) st.castling &= ~2;
    }
    if (std::abs(cap) == 4) {
        if (ts == 0) st.castling &= ~4;
        if (ts == 7) st.castling &= ~8;
        if (ts == 56) st.castling &= ~1;
        if (ts == 63) st.castling &= ~2;
    }

    // Castling: also moves the rook
    if (std::abs(p) == 6 && std::abs(fc - tc) == 2) {
        int r1, r2, ri = (side == 0) ? 3 : 9;
        if (tc > fc) { r1 = tr * 8 + 7; r2 = tr * 8 + 5; } else { r1 = tr * 8 + 0; r2 = tr * 8 + 3; }
        clear_bit(&st.pieces[ri], r1); clear_bit(&st.colors[side], r1);
        set_bit(&st.pieces[ri], r2); set_bit(&st.colors[side], r2);
        st.zkey ^= zobrist::Z_PIECES[ri][r1];
        st.zkey ^= zobrist::Z_PIECES[ri][r2];
    }

    // Automatic promotion to queen (same choice as the original engine — no
    // different promotion piece selection is exposed anywhere else in the project)
    int np = ((std::abs(p) == 1) && (tr == 0 || tr == 7)) ? ((side == 0) ? 4 : 10) : pidx;
    set_bit(&st.pieces[np], ts);
    set_bit(&st.colors[side], ts);
    st.zkey ^= zobrist::Z_PIECES[np][ts];

    st.ep_square = -1;
    if (std::abs(p) == 1 && std::abs(tr - fr) == 2) st.ep_square = (fs + ts) / 2;

    st.side_to_move = 1 - side;
    if (side == 1) st.fullmove_number++;

    st.zkey ^= zobrist::Z_SIDE;
    st.zkey ^= zobrist::Z_CASTLING[st.castling];
    st.zkey ^= (st.ep_square != -1) ? zobrist::Z_EP[st.ep_square] : zobrist::Z_EP[64];
}

void ChessPosition::pop() {
    if (history_ptr_ > 0) {
        history_ptr_--;
        current_ = history_[history_ptr_];
    }
}

std::array<std::array<int8_t, 8>, 8> ChessPosition::board() const {
    std::array<std::array<int8_t, 8>, 8> out{};
    for (int i = 0; i < 12; i++) {
        Bitboard b = current_.pieces[i];
        int8_t pval = (i < 6) ? static_cast<int8_t>(i + 1) : static_cast<int8_t>(-(i - 5));
        while (b) {
            int sq = pop_lsb(&b);
            out[sq / 8][sq % 8] = pval;
        }
    }
    return out;
}
