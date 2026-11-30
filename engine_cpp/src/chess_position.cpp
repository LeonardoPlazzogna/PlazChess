#include "chess_position.hpp"
#include "zobrist.hpp"
#include "bits.hpp"
#include <cstdlib>
#include <cstring>
#include <sstream>

void ChessPosition::reset() {
    BoardState& st = current_;
    for (int i = 0; i < 12; i++) st.pieces[i] = 0;
    st.colors[0] = st.colors[1] = 0;

    // The starting position.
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
    // history_ is a vector that grows as needed, so every push() saves its
    // snapshot and the matching pop() restores it, however long the line.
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

    // A pawn reaching the last rank becomes the move's piece: a queen unless
    // the move is an underpromotion (generated only with --underpromotion).
    int np = ((std::abs(p) == 1) && (tr == 0 || tr == 7)) ? (side == 0 ? 0 : 6) + promo_piece(m.promo) : pidx;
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


bool ChessPosition::set_fen(const std::string& fen, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why + ": " + fen;
        return false;
    };
    std::istringstream in(fen);
    std::string placement, side, castling = "-", ep = "-";
    int halfmove = 0, fullmove = 1;
    if (!(in >> placement >> side)) return fail("a FEN needs at least the placement and the side to move");
    if (in >> castling && in >> ep) {
        int h = 0, f = 0;
        if (in >> h) {
            halfmove = h;
            if (in >> f) fullmove = f;
        }
    }
    BoardState st;
    int row = 7, col = 0;
    for (char c : placement) {
        if (c == '/') {
            if (col != 8 || row == 0) return fail("each rank needs 8 squares, and there are 8 ranks");
            row--;
            col = 0;
        } else if (c >= '1' && c <= '8') {
            col += c - '0';
            if (col > 8) return fail("a rank longer than 8 squares");
        } else {
            static const char LETTERS[] = "PNBRQKpnbrqk";
            const char* q = std::strchr(LETTERS, c);
            if (!q || col > 7) return fail(std::string("bad piece or rank: '") + c + "'");
            set_bit(&st.pieces[q - LETTERS], row * 8 + col);  // 0-5 White, 6-11 Black, as board.hpp
            col++;
        }
    }
    if (row != 0 || col != 8) return fail("the placement needs 8 complete ranks");
    for (int i = 0; i < 6; i++) st.colors[0] |= st.pieces[i];
    for (int i = 6; i < 12; i++) st.colors[1] |= st.pieces[i];
    if (__builtin_popcountll(st.pieces[5]) != 1 || __builtin_popcountll(st.pieces[11]) != 1)
        return fail("one king per side");
    if (side != "w" && side != "b") return fail("the side to move is w or b");
    st.side_to_move = side == "w" ? 0 : 1;
    st.castling = 0;
    if (castling != "-") {
        for (char c : castling) {
            if (c == 'K') st.castling |= 8;
            else if (c == 'Q') st.castling |= 4;
            else if (c == 'k') st.castling |= 2;
            else if (c == 'q') st.castling |= 1;
            else return fail("bad castling rights");
        }
    }
    st.ep_square = -1;
    if (ep != "-") {
        if (ep.size() != 2 || ep[0] < 'a' || ep[0] > 'h' || (ep[1] != '3' && ep[1] != '6'))
            return fail("bad en passant square");
        st.ep_square = (ep[1] - '1') * 8 + (ep[0] - 'a');
    }
    st.halfmove_clock = halfmove;
    st.fullmove_number = fullmove;
    st.zkey = zobrist::compute_zkey(st);
    current_ = st;
    history_ptr_ = 0;
    if (history_.empty()) history_.reserve(1024);
    return true;
}

std::string ChessPosition::fen() const {
    const BoardState& st = current_;
    std::string out;
    for (int row = 7; row >= 0; row--) {
        int empty = 0;
        for (int col = 0; col < 8; col++) {
            int p = get_piece_at(st, row * 8 + col);
            if (!p) {
                empty++;
                continue;
            }
            if (empty) out += static_cast<char>('0' + empty);
            empty = 0;
            out += (p > 0 ? "PNBRQK" : "pnbrqk")[std::abs(p) - 1];
        }
        if (empty) out += static_cast<char>('0' + empty);
        if (row) out += '/';
    }
    out += st.side_to_move == 0 ? " w " : " b ";
    std::string rights;
    if (st.castling & 8) rights += 'K';
    if (st.castling & 4) rights += 'Q';
    if (st.castling & 2) rights += 'k';
    if (st.castling & 1) rights += 'q';
    out += rights.empty() ? "-" : rights;
    out += ' ';
    if (st.ep_square >= 0) {
        out += static_cast<char>('a' + st.ep_square % 8);
        out += static_cast<char>('1' + st.ep_square / 8);
    } else {
        out += '-';
    }
    return out + " " + std::to_string(st.halfmove_clock) + " " + std::to_string(st.fullmove_number);
}
