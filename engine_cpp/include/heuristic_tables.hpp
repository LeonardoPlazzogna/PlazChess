#pragma once
#include <array>

// Tables for the bootstrap heuristic (HeuristicEvaluator), active
// exclusively in cycle 1 of 1000 (HEURISTIC_CYCLES=1) before the neural
// network is trained.
namespace heuristic_tables {

// PST[piece][row][col], piece 1..6 (Pawn,Knight,Bishop,Rook,Queen,King),
// index 0 unused. Row 0 = rank 1 (White POV); for Black it's mirrored with
// row (7-r).
extern const std::array<std::array<std::array<float, 8>, 8>, 7> PST;

// Piece values of the exchange evaluation (bishop=3.2, king=100).
extern const std::array<float, 7> W_SEE;

// W used in heuristic_policy_push: bishop=3.2
extern const std::array<float, 7> W_MOVE;

// Weights used in material_white: bishop=3 (W_MOVE has 3.2).
extern const std::array<float, 7> W_MATERIAL;

}  // namespace heuristic_tables
