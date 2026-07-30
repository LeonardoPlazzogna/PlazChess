#include "opening_book.hpp"

namespace opening_book {

namespace {

// Same parser as the prototype's _uci_to_move: "e2e4" -> move (fr,fc,tr,tc)
// with row 0 = rank 1 (convention already used throughout the C++ engine,
// consistent with the prototype's Python wrapper).
Move parse_uci(const char* s) {
    Move m;
    m.fc = static_cast<int8_t>(s[0] - 'a');
    m.fr = static_cast<int8_t>(s[1] - '1');
    m.tc = static_cast<int8_t>(s[2] - 'a');
    m.tr = static_cast<int8_t>(s[3] - '1');
    return m;
}

std::vector<Move> parse_line(std::initializer_list<const char*> uci_moves) {
    std::vector<Move> line;
    line.reserve(uci_moves.size());
    for (const char* u : uci_moves) line.push_back(parse_uci(u));
    return line;
}

// 1:1 port of the prototype's _OPENING_BOOK_UCI, same 23 lines in the same
// order — including the duplicated "Two Knights (quiet)" line, which was
// present that way in the prototype too.
std::vector<std::vector<Move>> build_lines() {
    return {
        // ----- Open Games -----
        // Italian (Giuoco Piano)
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6"}),
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5"}),
        // Two Knights (quiet)
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5"}),
        // Two Knights (main tactical branch start)
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5"}),

        // Ruy Lopez
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"}),
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g7g6", "c2c3", "f8g7"}),

        // Scotch
        parse_line({"e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6"}),

        // ----- Semi-open (Sicilian, Caro-Kann, Scandinavian) -----
        parse_line({"e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"}),
        parse_line({"e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "b8c6"}),
        parse_line({"e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "a7a6"}),

        // Caro-Kann Advance
        parse_line({"e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "f7f5", "g2g3", "e7e6"}),
        parse_line({"e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5", "g1f3", "e7e6"}),
        // Caro-Kann Classical (4...Bf5)
        parse_line({"e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"}),
        parse_line({"e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6"}),
        // Caro-Kann Exchange
        parse_line({"e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5", "g1f3", "b8c6"}),

        // Scandinavian
        parse_line({"e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "c7c6"}),

        // ----- French & Pirc/KID shells for variety -----
        parse_line({"e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "c7c5", "g1f3", "b8c6"}),
        parse_line({"e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "g1f3", "f8g7"}),

        // ----- Closed Games (d4) -----
        parse_line({"d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b1c3", "f8e7"}),
        parse_line({"d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b1c3", "f8b4"}),
        parse_line({"d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"}),

        // ----- English / Flank -----
        parse_line({"c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4"}),
        parse_line({"c2c4", "c7c5", "g1f3", "g8f6", "g2g3", "b8c6", "f1g2", "e7e6"}),
    };
}

}  // namespace

const std::vector<std::vector<Move>>& lines() {
    static const std::vector<std::vector<Move>> book = build_lines();
    return book;
}

}  // namespace opening_book
