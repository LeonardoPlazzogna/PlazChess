#include "pgn.hpp"
#include "san.hpp"
#include <chrono>
#include <cstdio>
#include <ctime>

namespace pgn {

TerminationResult map_termination_and_result(game_rules::Termination term, int winner) {
    using T = game_rules::Termination;
    std::string term_str = game_rules::termination_name(term);

    // A game adjudicated by the tablebases gets the result of the probe.
    if (term == T::Checkmate || term == T::Resign || (term == T::Tablebase && winner != 0)) {
        return {term_str, (winner == 1) ? "1-0" : "0-1"};
    }
    // stalemate/threefold repetition/50-move/quickdraw/anything else -> draw
    return {term_str, "1/2-1/2"};
}

std::string build_pgn(const std::vector<Move>& moves, const std::string& phase, int game_idx,
                       const std::string& termination, const std::string& result_str,
                       const std::string& date_yyyy_mm_dd) {
    auto san_moves = san::san_list_from_moves(moves);
    int ply_count = static_cast<int>(san_moves.size());

    std::string tags;
    tags += "[Event \"Self-Play " + phase + " " + std::to_string(game_idx) + "\"]\n";
    tags += "[Site \"Local\"]\n";
    tags += "[Date \"" + date_yyyy_mm_dd + "\"]\n";
    tags += "[Round \"" + std::to_string(game_idx) + "\"]\n";
    tags += "[White \"Agent (W)\"]\n";
    tags += "[Black \"Agent (B)\"]\n";
    tags += "[Result \"" + result_str + "\"]\n";
    tags += "[Termination \"" + termination + "\"]\n";
    tags += "[PlyCount \"" + std::to_string(ply_count) + "\"]\n";
    tags += "[Variant \"Standard\"]\n";
    tags += "[TimeControl \"-\"]\n";

    std::string body;
    for (int idx = 1; idx <= ply_count; idx++) {
        if (idx % 2 == 1) {
            if (!body.empty()) body += " ";
            body += std::to_string((idx + 1) / 2) + ". " + san_moves[idx - 1];
        } else {
            body += " " + san_moves[idx - 1];
        }
    }
    if (!body.empty()) body += " ";
    body += result_str;

    return tags + "\n" + body + "\n";
}

std::string today_yyyy_mm_dd() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d.%02d.%02d", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday);
    return std::string(buf);
}

}  // namespace pgn
