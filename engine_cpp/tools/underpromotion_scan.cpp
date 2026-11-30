// Positions where only an underpromotion keeps the best result, found by
// asking the tablebases about random endgames: the side to move has a pawn on
// its 7th rank, plus up to two more pieces of either color. Each position
// whose best result (win, or draw) only underpromotions reach is printed with
// those moves and what the queen promotions give:
//
//   W|B win|draw FEN ; moves ; e7e8q:<result> ...
//
// usage: underpromotion_scan SYZYGY_DIR [samples] [seed]
// Needs WITH_SYZYGY (otherwise the tables never load).

#include "board.hpp"
#include "chess_position.hpp"
#include "engine_init.hpp"
#include "movegen.hpp"
#include "opening_book.hpp"
#include "syzygy.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

const char* wdl_name(syzygy::Wdl w) {
    using W = syzygy::Wdl;
    switch (w) {
        case W::Win: return "win";
        case W::CursedWin: return "cursed-win";
        case W::Draw: return "draw";
        case W::BlessedLoss: return "blessed-loss";
        case W::Loss: return "loss";
        default: return "fail";
    }
}

// A random position, as a FEN, with `side` (0 White, 1 Black) to move and a
// pawn of its on its 7th rank; "" when the placement is not a legal position.
std::string random_fen(std::mt19937_64& rng, int side) {
    std::array<char, 64> board{};
    board.fill(0);
    auto free_square = [&](int lo, int hi) {  // rows lo..hi
        for (;;) {
            const int sq = std::uniform_int_distribution<int>(lo * 8, hi * 8 + 7)(rng);
            if (!board[sq]) return sq;
        }
    };
    const int pawn_row = side == 0 ? 6 : 1;
    board[free_square(pawn_row, pawn_row)] = side == 0 ? 'P' : 'p';
    board[free_square(0, 7)] = 'K';
    board[free_square(0, 7)] = 'k';
    const int extra = std::uniform_int_distribution<int>(0, 2)(rng);
    for (int i = 0; i < extra; i++) {
        const char type = "qrbnp"[std::uniform_int_distribution<int>(0, 4)(rng)];
        const bool white = rng() & 1;
        board[type == 'p' ? free_square(1, 6) : free_square(0, 7)] = white ? static_cast<char>(type - 32) : type;
    }
    std::string fen;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int c = 0; c < 8; c++) {
            const char p = board[r * 8 + c];
            if (!p) { empty++; continue; }
            if (empty) fen += static_cast<char>('0' + empty);
            empty = 0;
            fen += p;
        }
        if (empty) fen += static_cast<char>('0' + empty);
        if (r) fen += '/';
    }
    fen += side == 0 ? " w - - 0 1" : " b - - 0 1";
    ChessPosition pos;
    if (!pos.set_fen(fen)) return "";
    // the side that just moved must not be in check, the kings not touching
    if (pos.in_check(-pos.current_player())) return "";
    int wk = -1, bk = -1;
    for (int sq = 0; sq < 64; sq++) {
        if (board[sq] == 'K') wk = sq;
        if (board[sq] == 'k') bk = sq;
    }
    if (std::abs(wk / 8 - bk / 8) <= 1 && std::abs(wk % 8 - bk % 8) <= 1) return "";
    return fen;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: underpromotion_scan SYZYGY_DIR [samples] [seed]\n");
        return 2;
    }
    init_engine_tables();
    movegen::set_underpromotion(true);
    if (!syzygy::init(argv[1])) {
        std::fprintf(stderr, "no tablebases in %s\n", argv[1]);
        return 2;
    }
    const long samples = argc > 2 ? std::atol(argv[2]) : 200000;
    std::mt19937_64 rng(argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 20261025ULL);
    long probed = 0, found[2] = {0, 0};
    std::set<std::string> seen;
    for (long k = 0; k < samples; k++) {
        const int side = static_cast<int>(k & 1);
        const std::string fen = random_fen(rng, side);
        if (fen.empty() || !seen.insert(fen).second) continue;
        ChessPosition pos;
        pos.set_fen(fen);
        std::vector<syzygy::RootMoveResult> moves;
        if (!syzygy::root_moves(pos.state(), &moves)) continue;
        probed++;
        syzygy::Wdl best = syzygy::Wdl::Fail;
        for (const auto& m : moves) best = std::max(best, m.wdl);
        if (best != syzygy::Wdl::Win && best != syzygy::Wdl::Draw) continue;
        auto uci = [](const syzygy::RootMove& r) {
            Move mv;
            mv.fr = static_cast<int8_t>(r.from / 8);
            mv.fc = static_cast<int8_t>(r.from % 8);
            mv.tr = static_cast<int8_t>(r.to / 8);
            mv.tc = static_cast<int8_t>(r.to % 8);
            return opening_book::to_uci(mv);
        };
        bool only_under = true;
        std::string list, queen;
        for (const auto& m : moves) {
            const bool promotion = std::abs(get_piece_at(pos.state(), m.move.from)) == 1 &&
                                   (m.move.to / 8 == 0 || m.move.to / 8 == 7);
            if (m.wdl == best) {
                only_under = only_under && promotion && m.move.promo != 0;
                list += (list.empty() ? "" : " ") + uci(m.move) + "qrbn"[m.move.promo];
            }
            if (promotion && m.move.promo == 0)  // the queen promotions and what they give
                queen += (queen.empty() ? "" : " ") + uci(m.move) + "q:" + wdl_name(m.wdl);
        }
        if (!only_under) continue;
        found[side]++;
        std::printf("%s %s %s ; %s ; %s\n", side == 0 ? "W" : "B", wdl_name(best), fen.c_str(), list.c_str(),
                    queen.c_str());
    }
    std::fprintf(stderr, "underpromotion_scan: %ld positions probed, %ld White and %ld Black found\n", probed,
                 found[0], found[1]);
    syzygy::shutdown();
    return 0;
}
