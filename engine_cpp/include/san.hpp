#pragma once
#include <string>
#include <vector>
#include "chess_position.hpp"

// Port of the Python prototype's san_list_from_moves: standard SAN notation
// for a sequence of moves from the starting position. Disambiguation
// deliberately DIVERGES from the prototype, which computed need_file and
// need_rank independently and therefore over-disambiguated; here the
// standard SAN rule is applied (file alone if no other candidate shares it,
// otherwise rank alone, otherwise both) — see the note in san.cpp. The basic
// SAN rules (piece letter, 'x' capture, O-O/O-O-O castling, promotion, +/#)
// are the universal chess notation standard.
namespace san {

std::vector<std::string> san_list_from_moves(const std::vector<Move>& moves);

}  // namespace san
