#pragma once
#include <cstdint>
#include "board.hpp"

// Move generation (bitboards + PEXT). PEXT needs BMI2; the UCI build brings
// a software version for processors without it (uci/portable).

namespace movegen {

// Idempotent: initializes the attack tables (knight, king, pawns, PEXT
// rook/bishop). Zobrist is initialized separately with zobrist::init() (see
// engine_init.hpp for a combined init).
void init();

Bitboard get_sliding_attacks(int piece_type, int sq, Bitboard occ);  // piece_type: 2=bishop,3=rook,4=queen
bool is_square_attacked(const BoardState& st, int sq, int attacker_side);
bool in_check(const BoardState& st, int side);

// Applies the move to a COPY of st and checks that the side that moved isn't
// left in check (used both for move generation and for has_legal_moves) -
// doesn't update zobrist/history, only used to test legality.
bool test_move_legality(const BoardState& st, int fr, int fc, int tr, int tc);

bool has_legal_moves(const BoardState& st);

// Underpromotions (to a rook, a bishop, a knight) as moves of their own,
// beside the queen promotion. Off by default, and then every promotion is a
// queen. Set once at start (--underpromotion), before any
// thread generates moves.
void set_underpromotion(bool on);
bool underpromotion();

struct LegalMoveList {
    // move_to_index(): from_square*64 + to_square, an underpromotion's piece
    // in bits 12-13. No position has more than 218 legal moves,
    // underpromotions included.
    uint16_t moves[256];
    int count = 0;
};

// The legal moves of a position.
LegalMoveList generate_legal_moves(const BoardState& st);

}  // namespace movegen
