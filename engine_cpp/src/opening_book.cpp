#include "opening_book.hpp"

#include <cstring>
#include <fstream>
#include <sstream>

#include "chess_position.hpp"
#include "movegen.hpp"
#include "san.hpp"

namespace opening_book {

namespace {

// "e2e4" -> move (fr,fc,tr,tc), row 0 = rank 1.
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

// The built-in book: 23 lines, "Two Knights (quiet)" among them twice.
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

std::vector<std::vector<Move>>& loaded_lines();
bool loaded_in_use();

const std::vector<std::vector<Move>>& lines() {
    if (loaded_in_use()) return loaded_lines();
    static const std::vector<std::vector<Move>> book = build_lines();
    return book;
}

namespace {
std::vector<std::vector<Move>> g_loaded;
bool g_use_loaded = false;

// "e2e4"; with --underpromotion also a promotion with its piece, "e7e8n".
bool parse_uci_token(const std::string& t, Move* m) {
    const bool piece = movegen::underpromotion() && t.size() == 5;
    if (t.size() != 4 && !piece) return false;
    for (int i : {0, 2})
        if (t[i] < 'a' || t[i] > 'h') return false;
    for (int i : {1, 3})
        if (t[i] < '1' || t[i] > '8') return false;
    *m = parse_uci(t.c_str());
    if (piece) {
        const char* p = std::strchr("qrbn", t[4]);
        if (p == nullptr) return false;
        m->promo = static_cast<uint8_t>(p - "qrbn");
    }
    return true;
}

std::string strip_annotations(std::string s) {
    while (!s.empty() && (s.back() == '+' || s.back() == '#' || s.back() == '!' || s.back() == '?')) s.pop_back();
    return s;
}
}  // namespace

size_t load_file(const std::string& path, std::string* err) {
    std::ifstream f(path);
    if (!f) {
        *err = "cannot open " + path;
        return 0;
    }
    std::vector<std::vector<Move>> lines_read;
    std::string text;
    int number = 0;
    while (std::getline(f, text)) {
        number++;
        auto hash = text.find('#');
        if (hash != std::string::npos) text.resize(hash);
        std::istringstream in(text);
        std::vector<Move> line;
        std::string tok;
        while (in >> tok) {
            Move m;
            if (!parse_uci_token(tok, &m)) {
                *err = path + ":" + std::to_string(number) + ": not a UCI move: " + tok;
                return 0;
            }
            line.push_back(m);
        }
        if (!line.empty()) lines_read.push_back(std::move(line));
    }
    if (lines_read.empty()) {
        *err = path + ": no lines";
        return 0;
    }
    g_loaded = std::move(lines_read);
    g_use_loaded = true;
    return g_loaded.size();
}

void use_builtin_lines() { g_use_loaded = false; }
std::vector<std::vector<Move>>& loaded_lines() { return g_loaded; }
bool loaded_in_use() { return g_use_loaded; }

bool parse_san_line(const std::string& movetext, std::vector<Move>* out) {
    out->clear();
    std::istringstream in(movetext);
    std::string tok;
    while (in >> tok) {
        if (tok.find('.') != std::string::npos || tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*")
            continue;  // move numbers and results
        tok = strip_annotations(tok);
        // promotions only with --underpromotion, when SAN names the piece of a move
        if (tok.empty() || (!movegen::underpromotion() && tok.find('=') != std::string::npos)) return false;
        ChessPosition pos;
        pos.reset();
        for (const Move& m : *out) pos.push(m);
        auto legal = pos.legal_moves();
        int found = 0;
        Move hit{};
        for (int i = 0; i < legal.count; i++) {
            Move cand = index_to_move(legal.moves[i]);
            std::vector<Move> line = *out;
            line.push_back(cand);
            if (strip_annotations(san::san_list_from_moves(line).back()) == tok) {
                found++;
                hit = cand;
            }
        }
        if (found != 1) return false;
        out->push_back(hit);
    }
    return !out->empty();
}

std::string to_uci(const Move& m) {
    std::string s(4, ' ');
    s[0] = static_cast<char>('a' + m.fc);
    s[1] = static_cast<char>('1' + m.fr);
    s[2] = static_cast<char>('a' + m.tc);
    s[3] = static_cast<char>('1' + m.tr);
    return s;
}

}  // namespace opening_book
