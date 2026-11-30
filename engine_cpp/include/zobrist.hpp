#pragma once
#include "board.hpp"

// Zobrist tables, filled by an xorshift64 from the fixed seed 123456789.

namespace zobrist {

extern uint64_t Z_PIECES[12][64];
extern uint64_t Z_CASTLING[16];
extern uint64_t Z_EP[65];   // 0-63 + "no square" at index 64
extern uint64_t Z_SIDE;

void init();                 // idempotent
uint64_t compute_zkey(const BoardState& st);

}  // namespace zobrist
