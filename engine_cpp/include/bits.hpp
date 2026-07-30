#pragma once
#include <cstdint>
#include <bit>     // std::countr_zero (C++20) - replaces __builtin_ctzll/_BitScanForward64
#include "board.hpp"

// Direct port of the C prototype's bit-manipulation helpers.
// std::countr_zero is portable (MSVC/gcc/clang, C++20) and compiles down to
// a single hardware intrinsic equivalent to __builtin_ctzll/_BitScanForward64
// used in the original — no expected performance difference.

inline int pop_lsb(Bitboard* b) {
    if (*b == 0) return -1;
    int idx = std::countr_zero(*b);
    *b &= *b - 1;
    return idx;
}

inline int get_lsb(Bitboard b) {
    if (b == 0) return -1;
    return std::countr_zero(b);
}

inline void set_bit(Bitboard* b, int sq) { *b |= (1ULL << sq); }
inline void clear_bit(Bitboard* b, int sq) { *b &= ~(1ULL << sq); }
inline bool check_bit(Bitboard b, int sq) { return (b & (1ULL << sq)) != 0; }
