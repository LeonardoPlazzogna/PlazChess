#pragma once
#include <unordered_map>
#include "chess_position.hpp"

// Port of the Python prototype's ChessEnv.step(), with the checkmate/
// stalemate -> repetition -> 50-move ordering fix already applied.
// GameState adds position-repetition tracking and "natural" termination
// logic (checkmate/stalemate/repetition/50-move) on top of ChessPosition.
// Resign/quickdraw have their own logic in the game loop
// (selfplay_worker.hpp), which only kicks in if GameState hasn't already
// declared the game over — same priority order as the original.
namespace game_rules {

// Tablebase: game adjudicated by a Syzygy tablebase when the position enters
// the tables' domain (<= N pieces). The result is THEORETICAL/exact, not a
// product of play — used only if WITH_SYZYGY is enabled and a --syzygy-path
// was loaded (see syzygy.hpp / selfplay_worker.cpp).
// PlyLimit: the game loop ran out of max_plies without any other termination
// firing. It is a DISTINCT value from None on purpose: None means "not
// terminated" and is the initial value, so a game that still carries None at
// the end went through one of the loop's defensive breaks — an anomaly worth
// seeing, not the ordinary ply-limit case it used to be confused with.
enum class Termination { None, Checkmate, Stalemate, Threefold, FiftyMove, Resign, Quickdraw, Tablebase, PlyLimit };

struct StepResult {
    bool done = false;
    Termination termination = Termination::None;
};

class GameState {
public:
    GameState() { reset(); }

    void reset();
    StepResult step(const Move& m);

    ChessPosition& position() { return pos_; }
    const ChessPosition& position() const { return pos_; }
    const std::unordered_map<uint64_t, int>& position_counts() const { return position_counts_; }
    int ply_count() const { return ply_count_; }

private:
    ChessPosition pos_;
    std::unordered_map<uint64_t, int> position_counts_;
    int ply_count_ = 0;
};

// Termination string, same convention as the Python prototype's step()
// ("checkmate"/"stalemate"/"threefold"/"fifty-move"), plus those added by the
// self-play game loop ("resign"/"quickdraw"/"ply-limit") and "tablebase".
// "unknown" is reserved for None, i.e. a game that ended without any
// termination being set — see the note on the enum.
const char* termination_name(Termination t);

}  // namespace game_rules
