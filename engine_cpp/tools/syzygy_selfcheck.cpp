// Selfcheck for the parts of syzygy.cpp that do NOT depend on
// Fathom/tables: piece_count, probe_shape_ok, wdl_to_winner, and
// adjudicate()'s fallback when the tables aren't loaded. The real probe
// (tb_probe_wdl) must be validated on the target machine with the
// downloaded tables — see third_party/fathom/.
//
// Compilable anywhere (even without WITH_SYZYGY): in that case it also
// checks that adjudicate() always returns false (no tables) without crashing.

#include "syzygy.hpp"
#include "chess_position.hpp"
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

int failures = 0;
void check(const char* name, bool ok, long got = 0) {
    std::printf("%s %s", ok ? "  OK  " : " FAIL ", name);
    if (!ok) std::printf("   (got=%ld)", got);
    std::printf("\n");
    if (!ok) failures++;
}

// Manually builds a BoardState with the given pieces. Each piece: (pieces[]
// index 0-11, square 0-63). colors[] derived.
BoardState make_state(std::initializer_list<std::pair<int, int>> pcs, int stm, int castling = 0, int ep = -1) {
    BoardState st;
    for (auto [pi, sq] : pcs) {
        st.pieces[pi] |= (1ULL << sq);
        st.colors[pi < 6 ? 0 : 1] |= (1ULL << sq);
    }
    st.side_to_move = stm;
    st.castling = castling;
    st.ep_square = ep;
    return st;
}

// pieces[] indices: 0=P,1=N,2=B,3=R,4=Q,5=K (white); +6 for black.
constexpr int WK = 5, WQ = 4, WR = 3, BK = 11, BP = 6;

}  // namespace

int main() {
    using namespace syzygy;

    std::printf("=== syzygy pure functions ===\n");

    // KQ vs K: white king e1(4), white queen d1(3), black king e8(60). 3 pieces.
    BoardState kqk = make_state({{WK, 4}, {WQ, 3}, {BK, 60}}, /*stm=*/0);
    check("piece_count(KQvK) == 3", piece_count(kqk) == 3, piece_count(kqk));

    // 7 pieces (adding a few dummy pieces): outside the 6-man domain.
    BoardState seven = make_state(
        {{WK, 4}, {WQ, 3}, {WR, 0}, {BK, 60}, {BP, 48}, {BP, 49}, {BP, 50}}, 0);
    check("piece_count(7 pieces) == 7", piece_count(seven) == 7, piece_count(seven));

    // probe_shape_ok: no castling -> true; with castling rights -> false.
    check("probe_shape_ok without castling", probe_shape_ok(kqk) == true);
    BoardState with_castle = kqk;
    with_castle.castling = 0x8;  // white king (h1)
    check("probe_shape_ok with castling -> false", probe_shape_ok(with_castle) == false);

    // wdl_to_winner (stm_player: +1 white, -1 black).
    check("Win, white to move -> +1", wdl_to_winner(Wdl::Win, +1) == +1, wdl_to_winner(Wdl::Win, +1));
    check("Win, black to move -> -1", wdl_to_winner(Wdl::Win, -1) == -1, wdl_to_winner(Wdl::Win, -1));
    check("Loss, white to move -> -1", wdl_to_winner(Wdl::Loss, +1) == -1, wdl_to_winner(Wdl::Loss, +1));
    check("Loss, black to move -> +1", wdl_to_winner(Wdl::Loss, -1) == +1, wdl_to_winner(Wdl::Loss, -1));
    check("Draw -> 0", wdl_to_winner(Wdl::Draw, +1) == 0);
    check("CursedWin -> 0 (50-move)", wdl_to_winner(Wdl::CursedWin, +1) == 0);
    check("BlessedLoss -> 0 (50-move)", wdl_to_winner(Wdl::BlessedLoss, -1) == 0);

    // adjudicate() without loaded tables: always false, no crash, winner untouched.
    ChessPosition pos;  // starting position (32 pieces)
    int winner = 123;
    bool adj = adjudicate(pos, &winner);
    check("adjudicate without tables -> false", adj == false);
    check("winner untouched when false", winner == 123, winner);

    // --- optimal_policy (part 2): matching by (from,to), uniform, ignores promo ---
    std::printf("=== syzygy::optimal_policy (part 2, DTZ) ===\n");
    auto mk = [](int fr, int fc, int tr, int tc) { Move m; m.fr = fr; m.fc = fc; m.tr = tr; m.tc = tc; return m; };
    // e2e4=(12,28), d2d4=(11,27), g1f3=(6,21)
    std::vector<Move> legal = {mk(1, 4, 3, 4), mk(1, 3, 3, 3), mk(0, 6, 2, 5)};
    std::vector<RootMove> opt = {{12, 28}, {6, 21}};  // optimal: e2e4 and g1f3
    std::vector<std::pair<Move, float>> pi;
    int nm = optimal_policy(opt, legal, &pi);
    check("optimal_policy: 2 matched moves", nm == 2, nm);
    float sum = 0.0f;
    for (auto& pr : pi) sum += pr.second;
    check("optimal_policy: uniform weights (0.5)", pi.size() == 2 && std::fabs(pi[0].second - 0.5f) < 1e-6f);
    check("optimal_policy: weight sum = 1", std::fabs(sum - 1.0f) < 1e-6f, static_cast<long>(sum * 1000));
    // the matched moves are really e2e4 and g1f3 (not d2d4)
    bool ok_moves = true;
    for (auto& pr : pi) {
        int f = pr.first.fr * 8 + pr.first.fc, t = pr.first.tr * 8 + pr.first.tc;
        if (!((f == 12 && t == 28) || (f == 6 && t == 21))) ok_moves = false;
    }
    check("optimal_policy: matched e2e4/g1f3 (not d2d4)", ok_moves);
    std::vector<RootMove> opt_none = {{0, 63}};  // a1h8: no legal move matches
    std::vector<std::pair<Move, float>> pi2;
    check("optimal_policy: no match -> 0", optimal_policy(opt_none, legal, &pi2) == 0 && pi2.empty());
    // root_optimal without tables -> false, no crash
    ChessPosition pos2;
    std::vector<RootMove> ro;
    Wdl rw;
    int rdtz = 0;
    check("root_optimal without tables -> false", root_optimal(pos2.state(), &ro, &rw, &rdtz) == false);

    std::printf("\navailable()=%s max_pieces()=%d\n", available() ? "true" : "false", max_pieces());
    std::printf(failures == 0 ? "RESULT: ALL OK\n" : "RESULT: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
