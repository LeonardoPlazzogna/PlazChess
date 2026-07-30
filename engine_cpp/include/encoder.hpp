#pragma once
#include <array>
#include "board.hpp"
#include "feature_config.hpp"

class ChessPosition;  // forward declaration (defined in chess_position.hpp)

// Position encoding -> flattened [INPUT_PLANES,8,8] float32 tensor
// (plane*64 + row*8 + column). Layout in feature_config.hpp.
namespace encoder {

// Writes ONLY the 18 planes of the current position (absolute) at the start
// of the tensor, zeroing out history/repetitions/50-move. Used by the
// material/heuristic evaluators (which decode material from planes 0-11 and
// don't feed the network, so they don't need history).
void encode_current_only(const BoardState& st, std::array<float, feature::FEATURE_SIZE>* out);

// FULL encoding in ABSOLUTE coordinates: current block + HISTORY_LEN
// past positions (piece-planes) + 2 repetition planes + 1 50-move plane.
// Reads the history directly from `pos`.
void encode_position(const ChessPosition& pos, std::array<float, feature::FEATURE_SIZE>* out);

// Like encode_position but from the SIDE-TO-MOVE's point of view (consistent
// canonicalization of the whole stack if Black is to move). This is the
// encoding used for the network's input and for the dataset's X.
void encode_position_stm(const ChessPosition& pos, std::array<float, feature::FEATURE_SIZE>* out);

}  // namespace encoder
