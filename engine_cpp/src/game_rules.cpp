#include "game_rules.hpp"

namespace game_rules {

void GameState::reset() {
    pos_.reset();
    position_counts_.clear();
    ply_count_ = 0;
    position_counts_[pos_.zkey()] = 1;
}

StepResult GameState::step(const Move& m) {
    pos_.push(m);
    ply_count_++;
    int rep_count = ++position_counts_[pos_.zkey()];

    StepResult r;
    // Checkmate/stalemate ALWAYS take priority (they depend only on the
    // absence of legal moves in the current position) — same order already
    // fixed in the Python prototype's step().
    if (!pos_.has_legal_moves()) {
        r.done = true;
        r.termination = pos_.in_check(pos_.current_player()) ? Termination::Checkmate : Termination::Stalemate;
    } else if (rep_count >= 3) {
        r.done = true;
        r.termination = Termination::Threefold;
    } else if (pos_.halfmove_clock() >= 100) {
        r.done = true;
        r.termination = Termination::FiftyMove;
    }
    return r;
}

const char* termination_name(Termination t) {
    switch (t) {
        case Termination::Checkmate: return "checkmate";
        case Termination::Stalemate: return "stalemate";
        case Termination::Threefold: return "threefold";
        case Termination::FiftyMove: return "fifty-move";
        case Termination::Resign: return "resign";
        case Termination::Quickdraw: return "quickdraw";
        case Termination::Tablebase: return "tablebase";
        case Termination::PlyLimit: return "ply-limit";
        default: return "unknown";
    }
}

}  // namespace game_rules
