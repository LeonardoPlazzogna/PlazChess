#pragma once
#include <string>
#include <vector>
#include "game_rules.hpp"
#include "move.hpp"

// Port of the Python prototype's map_termination_and_result and pgn_from_game.
namespace pgn {

struct TerminationResult {
    std::string termination;  // string for the [Termination] tag
    std::string result_str;   // "1-0" / "0-1" / "1/2-1/2"
};

// winner: +1/-1/0 (0 = no winner, already computed by the caller as in
// selfplay_worker.cpp: winner=-current_player only for checkmate/resign).
TerminationResult map_termination_and_result(game_rules::Termination term, int winner);

// date_yyyy_mm_dd: date to put in the [Date] tag (provided by the caller,
// see today_yyyy_mm_dd() below, so the function stays deterministic/testable).
std::string build_pgn(const std::vector<Move>& moves, const std::string& phase, int game_idx,
                       const std::string& termination, const std::string& result_str,
                       const std::string& date_yyyy_mm_dd);

std::string today_yyyy_mm_dd();

}  // namespace pgn
