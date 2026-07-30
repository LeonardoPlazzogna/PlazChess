#pragma once

// SINGLE configuration for the network's input representation.
// The whole C++ pipeline (encoder, InferenceRequest, evaluator, dataset,
// etc.) derives the feature size from here: changing HISTORY_LEN or the
// layout automatically updates every `std::array<float, feature::FEATURE_SIZE>`.
//
// Plane layout with HISTORY_LEN=7 -> INPUT_PLANES = 105 (in order), all 8x8:
//   [0 .. 17]     CURRENT position: 12 pieces + side to move + 4 castling + EP (as baseline)
//   [18 .. 101]   7 PAST positions x 12 piece-planes each (84 planes), from
//                 most recent to oldest (zero-padded before the start of the game)
//   [102 .. 103]  repetitions: plane 102 = current position already seen >=1 time
//                 in the history; plane 103 = >=2 times (broadcast over the whole 8x8)
//   [104]         50-move counter: halfmove_clock/100 (broadcast)
//
// (In general: 18 + HISTORY_LEN*12 + 2 + 1 planes. With HISTORY_LEN=4 -> 69.)
// Changing HISTORY_LEN automatically updates the offsets, INPUT_PLANES and
// FEATURE_SIZE, and therefore every downstream `std::array<float, feature::FEATURE_SIZE>`.
// Canonicalization (side-to-move perspective) is applied consistently to the
// WHOLE stack (see canonical.hpp).
namespace feature {

constexpr int HISTORY_LEN      = 7;                 // past positions included
constexpr int CURRENT_PLANES   = 18;                // current-position block
constexpr int PIECE_PLANES      = 12;               // piece-planes per position
constexpr int HISTORY_PLANES   = HISTORY_LEN * PIECE_PLANES;
constexpr int REPETITION_PLANES = 2;
constexpr int FIFTY_PLANES      = 1;

constexpr int INPUT_PLANES = CURRENT_PLANES + HISTORY_PLANES + REPETITION_PLANES + FIFTY_PLANES;
constexpr int FEATURE_SIZE = INPUT_PLANES * 64;     // floats per sample

// Offsets (in number of PLANES) of the blocks in the flattened tensor
// (values with HISTORY_LEN=7; recomputed automatically if it changes).
constexpr int OFF_CURRENT    = 0;
constexpr int OFF_HISTORY    = CURRENT_PLANES;                     // 18
constexpr int OFF_REPETITION = OFF_HISTORY + HISTORY_PLANES;       // 18 + 84 = 102
constexpr int OFF_FIFTY      = OFF_REPETITION + REPETITION_PLANES; // 104

// Indices of the special planes INSIDE the current block (0..17), unchanged.
constexpr int PLANE_TURN     = 12;
constexpr int PLANE_CASTLE_K = 13;  // K, Q, k, q -> 13,14,15,16
constexpr int PLANE_EP       = 17;

}  // namespace feature
