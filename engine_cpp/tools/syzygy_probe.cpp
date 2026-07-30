// Diagnostics for the REAL Syzygy probe (requires WITH_SYZYGY + downloaded
// tables). Probes a few KNOWN endgames deterministically — no game needs to
// reach an endgame. Validates on real hardware the chain that during
// development was only structural: table loading, tb_probe_wdl,
// tb_probe_root (DTZ), WDL->winner mapping, and optimal_policy (DTZ-optimal
// moves -> policy).
//
// USAGE:  syzygy_probe <tables-folder>
// Returns 0 if the known assertions hold (KQvK/KRvK won, KNvK draw), != 0
// otherwise (or if the tables fail to load).

#include "board.hpp"
#include "engine_init.hpp"
#include "move.hpp"
#include "movegen.hpp"
#include "syzygy.hpp"
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

// pieces[]: 0=P,1=N,2=B,3=R,4=Q,5=K (white); +6 black.
BoardState make_state(std::initializer_list<std::pair<int, int>> pcs, int stm) {
    BoardState st;
    for (auto [pi, sq] : pcs) {
        st.pieces[pi] |= (1ULL << sq);
        st.colors[pi < 6 ? 0 : 1] |= (1ULL << sq);
    }
    st.side_to_move = stm;
    return st;
}

const char* wdl_name(syzygy::Wdl w) {
    switch (w) {
        case syzygy::Wdl::Win: return "WIN";
        case syzygy::Wdl::CursedWin: return "CURSED_WIN";
        case syzygy::Wdl::Draw: return "DRAW";
        case syzygy::Wdl::BlessedLoss: return "BLESSED_LOSS";
        case syzygy::Wdl::Loss: return "LOSS";
        default: return "FAIL";
    }
}

std::string sq_name(int sq) {
    std::string s;
    s += static_cast<char>('a' + (sq % 8));
    s += static_cast<char>('1' + (sq / 8));
    return s;
}

// Probes a position: prints WDL/winner + DTZ + optimal moves, and checks the
// expected winner (expect_winner: +1 white / -1 black / 0 draw).
void probe(const char* name, const BoardState& st, int expect_winner) {
    syzygy::Wdl w = syzygy::probe_wdl(st);
    int stm = (st.side_to_move == 0) ? +1 : -1;
    int winner = syzygy::wdl_to_winner(w, stm);

    std::printf("%-8s  WDL=%-12s winner=%+d", name, wdl_name(w), winner);

    std::vector<syzygy::RootMove> opt;
    syzygy::Wdl rw;
    int dtz = 0;
    if (syzygy::root_optimal(st, &opt, &rw, &dtz)) {
        auto legal = movegen::generate_legal_moves(st);
        std::vector<Move> lv;
        lv.reserve(legal.count);
        for (int i = 0; i < legal.count; i++) lv.push_back(index_to_move(legal.moves[i]));
        std::vector<std::pair<Move, float>> pi;
        int nm = syzygy::optimal_policy(opt, lv, &pi);
        std::printf("  DTZ=%d optimal=%d matched=%d :", dtz, static_cast<int>(opt.size()), nm);
        for (auto& r : opt) std::printf(" %s%s", sq_name(r.from).c_str(), sq_name(r.to).c_str());
    } else {
        std::printf("  [root_optimal: n/a — missing DTZ tables?]");
    }

    bool ok = (winner == expect_winner);
    std::printf("   %s\n", ok ? "OK" : "FAIL(expected a different winner)");
    if (!ok) failures++;
}

}  // namespace

int main(int argc, char** argv) {
    init_engine_tables();  // movegen (PEXT/attack tables)
    if (argc < 2) {
        std::fprintf(stderr, "usage: syzygy_probe <syzygy-tables-folder>\n");
        return 2;
    }
    if (!syzygy::init(argv[1])) {
        std::fprintf(stderr, "[syzygy_probe] init failed or no table in '%s' "
                              "(binary without WITH_SYZYGY or wrong path).\n", argv[1]);
        return 1;
    }
    std::printf("[syzygy_probe] tables loaded: max %d pieces\n\n", syzygy::max_pieces());

    // Known endgames (3 pieces): require the 3-4-5 man tables.
    // White king e1(4), black king e8(60); extra white piece. White to move.
    probe("KQvK", make_state({{5, 4}, {4, 3}, {11, 60}}, 0), +1);   // Queen d1: won
    probe("KRvK", make_state({{5, 4}, {3, 0}, {11, 60}}, 0), +1);   // Rook a1: won
    probe("KNvK", make_state({{5, 4}, {1, 1}, {11, 60}}, 0), 0);    // Knight b1: draw (insufficient material)

    std::printf("\n%s\n", failures == 0 ? "SYZYGY PROBE: ALL OK" : "SYZYGY PROBE: FAILED");
    syzygy::shutdown();
    return failures == 0 ? 0 : 1;
}
