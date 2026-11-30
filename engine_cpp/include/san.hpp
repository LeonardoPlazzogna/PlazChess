#pragma once
#include <string>
#include <vector>
#include "chess_position.hpp"

// Standard SAN notation for a sequence of moves from the starting position.
// Disambiguation: the file alone if no other candidate shares it, otherwise
// the rank alone, otherwise both.
namespace san {

std::vector<std::string> san_list_from_moves(const std::vector<Move>& moves);

}  // namespace san
