#pragma once
#include "board.hpp"

// 1:1 port of the C prototype's Zobrist tables (same xorshift64, same seed
// 123456789, same generation order) — needed to get the same zkey
// distribution as the current engine (doesn't need to be bit-exact between
// the two engines, but the statistical quality of the keys must be the
// same).

namespace zobrist {

extern uint64_t Z_PIECES[12][64];
extern uint64_t Z_CASTLING[16];
extern uint64_t Z_EP[65];   // 0-63 + "no square" at index 64
extern uint64_t Z_SIDE;

void init();                 // idempotent, like init_tables() in the C prototype
uint64_t compute_zkey(const BoardState& st);

}  // namespace zobrist
