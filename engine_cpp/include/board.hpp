#pragma once
#include <cstdint>

// Direct port of the C prototype's BoardState, without PyObject_HEAD.
// pieces[] layout: 0-5 = White (Pawn,Knight,Bishop,Rook,Queen,King),
//                  6-11 = Black, same order.
// side_to_move: 0 = White, 1 = Black.
// castling: bit0=Black queenside(a8), bit1=Black kingside(h8), bit2=White queenside(a1), bit3=White kingside(h1)
//           (same convention as the C prototype: fs==0(a1)->~4, fs==7(h1)->~8,
//            fs==56(a8)->~1, fs==63(h8)->~2).
// ep_square: -1 if absent, otherwise the square index 0-63.

using Bitboard = uint64_t;

struct BoardState {
    Bitboard pieces[12] = {};
    Bitboard colors[2] = {};
    int side_to_move = 0;
    int ep_square = -1;
    int castling = 0;
    int halfmove_clock = 0;
    int fullmove_number = 1;
    uint64_t zkey = 0;
};

// Port of the C prototype's get_piece_at(). Returns the piece code:
// positive 1..6 for White (Pawn..King), negative for Black, 0 if the square
// is empty. Same convention used in ChessEnv_get_board.
inline int get_piece_at(const BoardState& st, int sq) {
    Bitboard mask = (1ULL << sq);
    if (!(mask & (st.colors[0] | st.colors[1]))) return 0;
    int side = (mask & st.colors[1]) ? 1 : 0;
    int offset = side * 6;
    for (int i = 0; i < 6; i++)
        if (st.pieces[offset + i] & mask) return (side == 0) ? (i + 1) : -(i + 1);
    return 0;
}
