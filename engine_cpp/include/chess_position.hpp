#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include "board.hpp"
#include "move.hpp"
#include "movegen.hpp"

// Port of the C prototype's ChessEnv, without PyObject_HEAD. Corresponds to
// the pure engine: reset/push/pop/legal_moves/in_check/board. Game logic
// (repetition count, step()/termination, resign, quickdraw) is a layer
// above (game_rules.hpp), mirroring the separation the prototype had
// between its C engine and its Python game wrapper.
class ChessPosition {
public:
    ChessPosition() { reset(); }

    void reset();

    // Applies the move (fr,fc,tr,tc) — MUST be legal, no check here, same
    // responsibility as apply_move()'s caller in the C prototype.
    void push(const Move& m);
    void pop();

    movegen::LegalMoveList legal_moves() const { return movegen::generate_legal_moves(current_); }
    bool has_legal_moves() const { return movegen::has_legal_moves(current_); }
    bool in_check(int player) const {
        int side = (player > 0) ? 0 : 1;
        return movegen::in_check(current_, side);
    }

    // +1 = White, -1 = Black (same convention as ChessEnv_get_curr).
    int current_player() const { return current_.side_to_move == 0 ? 1 : -1; }

    uint64_t zkey() const { return current_.zkey; }
    int halfmove_clock() const { return current_.halfmove_clock; }
    int castling_bits() const { return current_.castling; }
    int ep_square_idx() const { return current_.ep_square; }  // -1 if absent

    // done = 50-move rule reached OR no legal moves.
    // NOTE: this is just the C prototype's boolean flag (ChessEnv_get_done);
    // determining the RESULT (checkmate/stalemate/50-move, with the correct
    // priority order) is game_rules.hpp's responsibility, not this class's —
    // the same separation of responsibilities the prototype had between its
    // C engine and its Python step().
    bool done() const { return current_.halfmove_clock >= 100 || !movegen::has_legal_moves(current_); }

    // board[r][c]: same piece encoding as get_piece_at (positive=White).
    std::array<std::array<int8_t, 8>, 8> board() const;

    const BoardState& state() const { return current_; }

    // --- Accessors for the history-aware encoder ---
    // Position from k plies AGO: k=0 -> the immediately preceding state
    // (1 ply ago), k=1 -> 2 plies ago, ... Returns nullptr if not available
    // (before the start of the current line). history_ holds the snapshot
    // saved BEFORE each push(), so history_[history_ptr_-1] is the state
    // from 1 ply ago.
    const BoardState* history_at(int k) const {
        int idx = history_ptr_ - 1 - k;
        return (idx >= 0 && idx < static_cast<int>(history_.size())) ? &history_[idx] : nullptr;
    }
    // How many times the CURRENT position (same zkey) has already appeared
    // in the current line's history. Used for the repetition planes.
    int repetition_count() const {
        int c = 0;
        for (int i = 0; i < history_ptr_; i++)
            if (history_[i].zkey == current_.zkey) c++;
        return c;
    }

private:
    BoardState current_;
    // Vector, not a fixed-size array: history_ptr_ is limited only by
    // available memory, not by an arbitrary constant (bug fixed during the
    // rewrite — see the comment on push() in chess_position.cpp).
    // history_.size() can exceed history_ptr_ after a pop(): the slots
    // beyond history_ptr_ stay allocated and get reused by the next push()
    // instead of being resized, so the repeated push/pop cycles typical of
    // MCTS search don't cause reallocations once peak depth is reached.
    std::vector<BoardState> history_;
    int history_ptr_ = 0;
};
