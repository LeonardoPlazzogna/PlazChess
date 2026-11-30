// Opening book file from lichess-org/chess-openings TSV files (public domain:
// columns eco, name, pgn with the moves in SAN). One line per opening, moves
// in UCI notation, then "# ECO name". Openings with a token that is not a
// legal move are skipped, and those with a promotion unless --underpromotion
// is given (then a promotion is written with its piece, "f2g1n");
// repeated move sequences are kept once (the first name).
//
// usage: book_from_tsv [--underpromotion] OUT.txt IN.tsv [IN.tsv ...]
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "board.hpp"
#include "chess_position.hpp"
#include "engine_init.hpp"
#include "movegen.hpp"
#include "opening_book.hpp"

int main(int argc, char** argv) {
    init_engine_tables();  // before any ChessPosition (engine_init.hpp)
    if (argc > 1 && std::string(argv[1]) == "--underpromotion") {
        movegen::set_underpromotion(true);
        argv++;
        argc--;
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s [--underpromotion] OUT.txt IN.tsv [IN.tsv ...]\n", argv[0]);
        return 2;
    }
    std::ofstream out(argv[1]);
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[1]);
        return 2;
    }
    out << "# Opening book: lichess-org/chess-openings (public domain), converted by book_from_tsv\n";
    int read = 0, written = 0, repeated = 0, failed = 0;
    std::set<std::string> seen;
    for (int k = 2; k < argc; k++) {
        std::ifstream in(argv[k]);
        if (!in) {
            std::fprintf(stderr, "cannot read %s\n", argv[k]);
            return 2;
        }
        std::string row;
        while (std::getline(in, row)) {
            if (row.rfind("eco\t", 0) == 0 || row.empty()) continue;
            auto t1 = row.find('\t'), t2 = row.find('\t', t1 == std::string::npos ? t1 : t1 + 1);
            if (t1 == std::string::npos || t2 == std::string::npos) {
                failed++;
                continue;
            }
            read++;
            std::vector<Move> moves;
            if (!opening_book::parse_san_line(row.substr(t2 + 1), &moves)) {
                failed++;
                continue;
            }
            std::string uci;
            ChessPosition pos;
            pos.reset();
            for (const Move& m : moves) {
                uci += (uci.empty() ? "" : " ") + opening_book::to_uci(m);
                if (std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7))
                    uci += "qrbn"[m.promo & 3];  // only with --underpromotion: without, no promotion gets here
                pos.push(m);
            }
            if (!seen.insert(uci).second) {
                repeated++;
                continue;
            }
            out << uci << "  # " << row.substr(0, t1) << " " << row.substr(t1 + 1, t2 - t1 - 1) << "\n";
            written++;
        }
    }
    std::printf("openings read %d, written %d, repeated move sequences %d, skipped %d\n", read, written, repeated,
                failed);
    return written > 0 ? 0 : 1;
}
