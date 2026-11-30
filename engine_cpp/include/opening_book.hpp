#pragma once
#include <cstddef>
#include <string>
#include <vector>
#include "move.hpp"

// The built-in book: 23 opening lines in UCI notation, converted to
// (fr,fc,tr,tc). Used only probabilistically in the first plies (see
// game_rules.hpp / selfplay_worker), never as the sole source of
// diversification (that comes from the Dirichlet noise, mcts_tree.cpp).
namespace opening_book {
// The lines in use: the built-in 23, or those of load_file().
const std::vector<std::vector<Move>>& lines();
// Replaces the lines in use with a file's: one opening per line, moves in
// UCI notation separated by spaces ("e2e4 e7e5 g1f3"; with --underpromotion
// a promotion may name its piece, "e7e8n"), '#' starts a comment.
// Called once, before any game starts. Returns the number of lines loaded;
// 0 with *err set on failure, and then nothing is replaced.
size_t load_file(const std::string& path, std::string* err);
// Back to the built-in lines (tests).
void use_builtin_lines();
// Movetext in SAN from the starting position ("1. e4 e5 2. Nf3 Nc6") to
// moves: each token is matched against the SAN of every legal move. false
// if a token matches no legal move, or, without --underpromotion, is a
// promotion (the engine then has only the queen's).
bool parse_san_line(const std::string& movetext, std::vector<Move>* out);
// "e2e4".
std::string to_uci(const Move& m);
}  // namespace opening_book
