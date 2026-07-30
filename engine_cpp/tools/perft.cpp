// Validation of the chess engine port.
// Usage: perft [max_depth]   (default 5; 6 requires more time, ~119M nodes)
//
// Standard expected values for the starting position (Chess Programming Wiki,
// "Perft Results"): depth 1..6 -> 20, 400, 8902, 197281, 4865609, 119060324.

#include "chess_position.hpp"
#include "engine_init.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>

static uint64_t perft(ChessPosition& pos, int depth) {
    if (depth == 0) return 1;
    auto moves = pos.legal_moves();
    if (depth == 1) return static_cast<uint64_t>(moves.count);

    uint64_t nodes = 0;
    for (int i = 0; i < moves.count; i++) {
        Move m = index_to_move(moves.moves[i]);
        pos.push(m);
        nodes += perft(pos, depth - 1);
        pos.pop();
    }
    return nodes;
}

int main(int argc, char** argv) {
    init_engine_tables();

    int max_depth = 5;
    if (argc > 1) max_depth = std::atoi(argv[1]);
    if (max_depth < 1) max_depth = 1;
    if (max_depth > 6) {
        std::printf("Note: depth > 6 has no known reference values here, proceeding anyway.\n");
    }

    static const uint64_t expected[] = {1ULL, 20ULL, 400ULL, 8902ULL, 197281ULL, 4865609ULL, 119060324ULL};

    ChessPosition pos;
    bool all_ok = true;

    for (int d = 1; d <= max_depth; d++) {
        pos.reset();
        auto t0 = std::chrono::steady_clock::now();
        uint64_t n = perft(pos, d);
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();

        bool has_ref = (d <= 6);
        bool ok = !has_ref || (n == expected[d]);
        all_ok = all_ok && ok;

        if (has_ref) {
            std::printf("perft(%d) = %-12llu (expected %-12llu) %-8s [%.3fs, %.0f nodes/s]\n",
                        d, (unsigned long long)n, (unsigned long long)expected[d],
                        ok ? "OK" : "FAILED", secs, secs > 0 ? n / secs : 0.0);
        } else {
            std::printf("perft(%d) = %-12llu (no reference) [%.3fs]\n", d, (unsigned long long)n, secs);
        }
    }

    std::printf(all_ok ? "\nAll perft tests passed: move generation is correct.\n"
                        : "\nSOME PERFT TESTS FAILED: there is a bug in move generation.\n");
    return all_ok ? 0 : 1;
}
