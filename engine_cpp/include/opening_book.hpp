#pragma once
#include <vector>
#include "move.hpp"

// 1:1 port of the Python prototype's _OPENING_BOOK_UCI — same 23 opening
// lines, same UCI notation converted to (fr,fc,tr,tc). Used only
// probabilistically in the first plies (see game_rules.hpp / selfplay_worker),
// never as the sole source of diversification (that comes from the Dirichlet
// noise, already ported in mcts_tree.cpp).
namespace opening_book {

const std::vector<std::vector<Move>>& lines();

}  // namespace opening_book
