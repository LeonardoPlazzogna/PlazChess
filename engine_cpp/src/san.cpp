#include "san.hpp"
#include <cstdlib>

namespace san {

namespace {

char file_char(int c) { return static_cast<char>('a' + c); }
char rank_char(int r) { return static_cast<char>('1' + r); }

std::string square_str(int r, int c) {
    std::string s;
    s += file_char(c);
    s += rank_char(r);
    return s;
}

std::string piece_letter(int ap) {
    switch (ap) {
        case 2: return "N";
        case 3: return "B";
        case 4: return "R";
        case 5: return "Q";
        case 6: return "K";
        default: return "";  // pawn: no letter
    }
}

}  // namespace

std::vector<std::string> san_list_from_moves(const std::vector<Move>& moves) {
    ChessPosition pos;
    pos.reset();

    std::vector<std::string> out;
    out.reserve(moves.size());

    for (const Move& mv : moves) {
        auto board = pos.board();
        int8_t piece = board[mv.fr][mv.fc];
        int8_t target = board[mv.tr][mv.tc];
        int ap = std::abs(static_cast<int>(piece));

        bool is_ep = (ap == 1) && (mv.tr * 8 + mv.tc == pos.ep_square_idx()) && target == 0 && mv.fc != mv.tc;
        bool is_capture = (target != 0 && static_cast<int>(target) * static_cast<int>(piece) < 0) || is_ep;
        bool is_promo = (ap == 1) && ((piece > 0 && mv.tr == 7) || (piece < 0 && mv.tr == 0));
        bool is_castle = (ap == 6) && std::abs(mv.tc - mv.fc) == 2;

        std::string san_str;
        if (is_castle) {
            san_str = (mv.tc > mv.fc) ? "O-O" : "O-O-O";
        } else {
            std::string dest = square_str(mv.tr, mv.tc);

            if (ap != 1) {
                // FIXED BUG: the previous disambiguation computed
                // need_file/need_rank independently ("is there another piece
                // with a different file/rank than mine?"), which is the
                // logical inverse of the standard SAN rule and produced more
                // verbose notation than necessary in misaligned-ambiguity
                // cases (e.g. 3 knights arranged in a triangle, all files and
                // ranks different: it emitted "Na1xd3" instead of the correct
                // "Nad3"). Standard algorithm: try the file alone first
                // (valid if NO other candidate shares my file); if that's not
                // enough, try the rank alone (valid if NO other candidate
                // shares my rank); otherwise both are needed.
                auto legal = pos.legal_moves();
                std::vector<std::pair<int, int>> others;
                for (int i = 0; i < legal.count; i++) {
                    Move om = index_to_move(legal.moves[i]);
                    if (om.tr != mv.tr || om.tc != mv.tc) continue;
                    if (om.fr == mv.fr && om.fc == mv.fc) continue;
                    if (board[om.fr][om.fc] == piece) others.emplace_back(om.fr, om.fc);
                }
                std::string disamb;
                if (!others.empty()) {
                    bool same_file_exists = false, same_rank_exists = false;
                    for (auto& [r2, c2] : others) {
                        if (c2 == mv.fc) same_file_exists = true;
                        if (r2 == mv.fr) same_rank_exists = true;
                    }
                    if (!same_file_exists) {
                        disamb += file_char(mv.fc);
                    } else if (!same_rank_exists) {
                        disamb += rank_char(mv.fr);
                    } else {
                        disamb += file_char(mv.fc);
                        disamb += rank_char(mv.fr);
                    }
                }
                san_str = piece_letter(ap) + disamb + (is_capture ? "x" : "") + dest;
            } else {
                san_str = is_capture ? (std::string(1, file_char(mv.fc)) + "x" + dest) : dest;
            }
            if (is_promo) san_str += "=Q";
        }

        pos.push(mv);

        bool is_mate = !pos.has_legal_moves() && pos.in_check(pos.current_player());
        if (is_mate) {
            san_str += "#";
        } else if (pos.in_check(pos.current_player())) {
            san_str += "+";
        }

        out.push_back(san_str);
    }
    return out;
}

}  // namespace san
