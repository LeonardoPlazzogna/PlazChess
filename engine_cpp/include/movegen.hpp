#pragma once
#include <cstdint>
#include "board.hpp"

// 1:1 port of the C prototype's move generation (bitboard + PEXT).
// No software fallback for PEXT: same hardware dependency as the original
// engine (requires BMI2 - pre-Zen3 AMD suffers from this; changing it is out
// of scope for this rewrite, which keeps "exactly the same algorithm").

namespace movegen {

// Idempotent, like init_tables() in the C prototype: initializes the attack
// tables (knight, king, pawns, PEXT rook/bishop). Zobrist is initialized
// separately with zobrist::init() (see engine_init.hpp for a combined init).
void init();

Bitboard get_sliding_attacks(int piece_type, int sq, Bitboard occ);  // piece_type: 2=bishop,3=rook,4=queen
bool is_square_attacked(const BoardState& st, int sq, int attacker_side);
bool in_check(const BoardState& st, int side);

// Applies the move to a COPY of st and checks that the side that moved isn't
// left in check. 1:1 port of test_move_legality (used both for move
// generation and for has_legal_moves) - doesn't update zobrist/history, only
// used to test legality.
bool test_move_legality(const BoardState& st, int fr, int fc, int tr, int tc);

bool has_legal_moves(const BoardState& st);

struct LegalMoveList {
    uint16_t moves[256];  // idx = from_square*64 + to_square
    int count = 0;
};

// Port of ChessEnv_legal_moves_indices.
LegalMoveList generate_legal_moves(const BoardState& st);

}  // namespace movegen
