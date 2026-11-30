#pragma once
#include <cstdint>

// A move as (fr, fc, tr, tc), row 0 = rank 1, plus the piece a pawn becomes:
// promo 0 = a queen, or no promotion at all, 1 = rook, 2 = bishop,
// 3 = knight. promo shares the byte of tc (both fit in 4 bits), so that a
// Move is 4 bytes.
struct Move {
    int8_t fr = 0, fc = 0, tr = 0;
    int8_t tc : 4 = 0;
    uint8_t promo : 4 = 0;

    bool operator==(const Move& o) const {
        return fr == o.fr && fc == o.fc && tr == o.tr && tc == o.tc && promo == o.promo;
    }
};
static_assert(sizeof(Move) == 4, "a Move must stay 4 bytes (see above)");

enum : int8_t { PROMO_QUEEN = 0, PROMO_ROOK = 1, PROMO_BISHOP = 2, PROMO_KNIGHT = 3 };

// The low 12 bits of a move index: from_square*64 + to_square.
constexpr uint16_t MOVE_SQUARES_MASK = 0x0FFF;

// idx = from_square*64 + to_square (the policy's from/to cells), with an
// underpromotion's piece in bits 12-13 (0 for a queen promotion and every
// other move).
inline uint16_t move_to_index(const Move& m) {
    int fs = m.fr * 8 + m.fc;
    int ts = m.tr * 8 + m.tc;
    return static_cast<uint16_t>((fs * 64 + ts) | ((m.promo & 3) << 12));
}

inline Move index_to_move(uint16_t idx) {
    int sq = idx & MOVE_SQUARES_MASK, fs = sq / 64, ts = sq % 64;
    Move m;
    m.fr = static_cast<int8_t>(fs / 8); m.fc = static_cast<int8_t>(fs % 8);
    m.tr = static_cast<int8_t>(ts / 8); m.tc = static_cast<int8_t>(ts % 8);
    m.promo = static_cast<int8_t>((idx >> 12) & 3);
    return m;
}

// The piece of a move index (PROMO_*), and its squares alone: the cell of
// the from/to policy arrays, which have no piece.
inline int promo_of(uint16_t idx) { return (idx >> 12) & 3; }
inline uint16_t squares_of(uint16_t idx) { return idx & MOVE_SQUARES_MASK; }

// The piece a promoting pawn becomes, as an index among a color's six
// (0-5 = Pawn, Knight, Bishop, Rook, Queen, King; see board.hpp).
inline int promo_piece(int promo) {
    static constexpr int PIECE[4] = {4, 3, 2, 1};
    return PIECE[promo & 3];
}

// The network's promotion head and the PP training target: the probability
// of each piece for each promotion of the side to move, in the canonical
// frame (rank 7 -> rank 8). 8 from-files x 3 directions (to-file - from-file
// + 1: 0 captures toward the a-file, 1 straight, 2 toward the h-file) x 4
// pieces (Move::promo), flattened in that order.
constexpr int PROMO_HEAD_SIZE = 8 * 3 * 4;
