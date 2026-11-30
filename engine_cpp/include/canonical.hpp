#pragma once
#include <cstdint>
#include <array>
#include "feature_config.hpp"
#include "move.hpp"

// Canonicalization of the "board + moves consistent" perspective.
//
// ALWAYS presents the position (and the whole history stack) from the side
// to move's point of view: side-to-move pieces on planes 0-5 of every block,
// moves always "pointing up". Improves sample efficiency.
//
// The CORRECT geometry for chess: VERTICAL flip (rows only, r -> 7-r) + piece
// color swap. COLUMNS stay unchanged (a 180° rotation would break castling
// semantics). Row convention: r=0 = rank 1 (White's back rank), r=7 = rank 8.
//
// The turn-plane (12 of the current block) stays the REAL side to move.
// Canonicalization concerns the spatial geometry (board + history) and the
// moves (policy).
namespace canonical {

// Vertical flip of a square (index 0..63 = r*8+c) -> r becomes 7-r.
inline int flip_square(int sq) {
    int r = sq / 8, c = sq % 8;
    return (7 - r) * 8 + c;
}

// Converts a factored move index (from*64+to, ABSOLUTE coordinates) into the
// canonical frame. If flip==false it's the identity. Involution. The piece of
// an underpromotion (bits 12-13, see move.hpp) is kept as it is.
inline uint16_t canon_move_index(uint16_t abs_idx, bool flip) {
    if (!flip) return abs_idx;
    int sq = abs_idx & MOVE_SQUARES_MASK, f = sq / 64, t = sq % 64;
    return static_cast<uint16_t>((abs_idx & ~MOVE_SQUARES_MASK) | (flip_square(f) * 64 + flip_square(t)));
}

// Canonicalizes IN-PLACE a block of 12 piece-planes (base -> plane 0 of the
// block): color swap (0-5 <-> 6-11) + row flip. Uses a temporary buffer
// because source and destination overlap.
inline void canonicalize_piece_block(float* base) {
    float tmp[feature::PIECE_PLANES * 64];
    for (int p = 0; p < feature::PIECE_PLANES; p++) {
        int src = (p < 6) ? (p + 6) : (p - 6);  // color swap
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                tmp[p * 64 + r * 8 + c] = base[src * 64 + (7 - r) * 8 + c];
    }
    for (int i = 0; i < feature::PIECE_PLANES * 64; i++) base[i] = tmp[i];
}

// Applies the canonical transformation in-place to the WHOLE tensor (current
// block + all history blocks), to be called only when it's Black to move.
//   - current block's pieces (0-11): color swap + row flip;
//   - current block's castling (13-16): swap K<->k (13<->15), Q<->q (14<->16);
//   - turn plane (12): UNCHANGED (real side to move);
//   - EP plane (17): UNCHANGED (column, invariant to the row flip);
//   - every history block (12 piece-planes): color swap + row flip;
//   - repetitions/50-move (broadcast): unchanged.
inline void canonicalize_stm(std::array<float, feature::FEATURE_SIZE>& d) {
    float* data = d.data();

    // Current block: pieces.
    canonicalize_piece_block(data + feature::OFF_CURRENT * 64);
    // Current block: castling (the side-to-move's rights go on the "White" planes).
    int cur = feature::OFF_CURRENT;
    for (int c = 0; c < 64; c++) {
        float t0 = d[(cur + 13) * 64 + c]; d[(cur + 13) * 64 + c] = d[(cur + 15) * 64 + c]; d[(cur + 15) * 64 + c] = t0;
        float t1 = d[(cur + 14) * 64 + c]; d[(cur + 14) * 64 + c] = d[(cur + 16) * 64 + c]; d[(cur + 16) * 64 + c] = t1;
    }
    // Turn (12) and EP (17): unchanged.

    // History blocks: pieces only.
    for (int k = 0; k < feature::HISTORY_LEN; k++)
        canonicalize_piece_block(data + (feature::OFF_HISTORY + k * feature::PIECE_PLANES) * 64);

    // Repetitions / 50-move (broadcast): unchanged.
}

}  // namespace canonical
