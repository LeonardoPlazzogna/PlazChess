// Move generation check: perft counts.
// Usage: perft [max_depth]   (default 5; 6 requires more time, ~119M nodes)
//        perft --fen FEN --depth N [--divide] [--underpromotion]
//
// Standard expected values for the starting position (Chess Programming Wiki,
// "Perft Results"): depth 1..6 -> 20, 400, 8902, 197281, 4865609, 119060324.
// With --fen it prints the count of the position at depth N ("Nodes
// searched: N"), and with --divide the count under each root move before it
// ("e7e8n: 12"), the way Stockfish's "go perft" does, so that the two compare
// line by line (tests/test_perft_stockfish.py). --underpromotion counts
// underpromotions as moves of their own, as standard perft does.

#include "chess_position.hpp"
#include "engine_init.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>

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

// UCI text of a move in pos: "e2e4", "e7e8q" (the piece letter on every
// promotion, queen included, as Stockfish prints them).
static std::string uci(const ChessPosition& pos, const Move& m) {
    std::string s = {static_cast<char>('a' + m.fc), static_cast<char>('1' + m.fr),
                     static_cast<char>('a' + m.tc), static_cast<char>('1' + m.tr)};
    if (std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7))
        s += "qrbn"[m.promo & 3];
    return s;
}

static int run_fen(const char* fen, int depth, bool divide) {
    ChessPosition pos;
    std::string err;
    if (!pos.set_fen(fen, &err)) {
        std::fprintf(stderr, "perft: %s\n", err.c_str());
        return 2;
    }
    uint64_t total = 0;
    if (divide && depth >= 1) {
        auto moves = pos.legal_moves();
        for (int i = 0; i < moves.count; i++) {
            Move m = index_to_move(moves.moves[i]);
            pos.push(m);
            uint64_t n = perft(pos, depth - 1);
            pos.pop();
            std::printf("%s: %llu\n", uci(pos, m).c_str(), (unsigned long long)n);
            total += n;
        }
        std::printf("\n");
    } else {
        total = perft(pos, depth);
    }
    std::printf("Nodes searched: %llu\n", (unsigned long long)total);
    return 0;
}

int main(int argc, char** argv) {
    init_engine_tables();

    if (argc > 1 && std::strncmp(argv[1], "--", 2) == 0) {
        const char* fen = nullptr;
        int depth = 1;
        bool divide = false;
        for (int i = 1; i < argc; i++) {
            if (!std::strcmp(argv[i], "--fen") && i + 1 < argc) fen = argv[++i];
            else if (!std::strcmp(argv[i], "--depth") && i + 1 < argc) depth = std::atoi(argv[++i]);
            else if (!std::strcmp(argv[i], "--divide")) divide = true;
            else if (!std::strcmp(argv[i], "--underpromotion")) movegen::set_underpromotion(true);
            else { std::fprintf(stderr, "perft: unknown argument %s\n", argv[i]); return 2; }
        }
        if (!fen) { std::fprintf(stderr, "perft: --fen is required with options\n"); return 2; }
        return run_fen(fen, depth, divide);
    }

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
