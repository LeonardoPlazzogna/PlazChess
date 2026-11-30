#pragma once
#include <string>
#include <utility>
#include <vector>
#include "board.hpp"
#include "move.hpp"

class ChessPosition;  // fwd (avoids dragging in chess_position.hpp here)

// -----------------------------------------------------------------------------
// Endgame adjudication via Syzygy tablebases (part 1: adjudication).
//
// When a self-play game enters the tables' domain (<= N pieces, typically 5
// or 6), the exact THEORETICAL RESULT replaces play: the training Z becomes
// correct instead of being the (often wrong) product of a network still weak
// in endgames.
//
// Backend: Fathom (jdart1/Fathom, public domain), vendored in
// third_party/fathom/ and compiled ONLY with -DWITH_SYZYGY=ON (see CMake and
// third_party/fathom/README.md). Without WITH_SYZYGY all functions are inert
// stubs (init()->false, probe->Fail), so the rest of the engine compiles and
// runs identically on a machine without the tables.
//
// The "pure" functions (piece_count / probe_shape_ok / wdl_to_winner) do NOT
// depend on Fathom and are always compiled and testable.
// -----------------------------------------------------------------------------
namespace syzygy {

// Syzygy's 5-valued WDL result (from the side-to-move's point of view).
// CursedWin = won but drawn by the 50-move rule; BlessedLoss = lost but held
// to a draw by the 50-move rule.
enum class Wdl { Fail, Loss, BlessedLoss, Draw, CursedWin, Win };

// --- PURE functions (independent of Fathom, always available) --------------

// Number of pieces on the board (popcount of the occupancy).
int piece_count(const BoardState& st);

// Is the position probeable BY SHAPE? Syzygy's WDL tables assume NO castling
// rights (with <= 6 pieces this is practically always true, but must be
// guaranteed).
bool probe_shape_ok(const BoardState& st);

// Maps a WDL (as seen by the side to move) to the game winner
// {+1 White, -1 Black, 0 draw}, UNDER the 50-move rule: cursed win and
// blessed loss become a draw (not convertible/holdable within 50 moves).
// stm_player = ChessPosition::current_player() (+1 White / -1 Black).
int wdl_to_winner(Wdl w, int stm_player);

// --- Fathom backend (active only with WITH_SYZYGY) --------------------------

// Loads the tables from the `path` directory (the .rtbw/.rtbz files).
// Returns true if at least one table was loaded. Must be called ONCE at
// startup, before launching the worker threads (tb_init is not thread-safe;
// probes are). Without WITH_SYZYGY: a no-op that returns false.
bool init(const std::string& path);
void shutdown();

// Maximum number of pieces covered by the loaded tables (0 if none).
int max_pieces();
inline bool available() { return max_pieces() > 0; }

// Probes the position's WDL; Wdl::Fail if unavailable/not probeable.
Wdl probe_wdl(const BoardState& st);

// Adjudicates the position: if probeable, returns true and writes *winner in
// {+1,-1,0}; otherwise false (the game continues normally).
bool adjudicate(const ChessPosition& pos, int* winner);

// -----------------------------------------------------------------------------
// PART 2: policy rescoring with DTZ.
//
// Besides the exact value (part 1), the DTZ tables give the OPTIMAL move(s)
// (root probe, which RESPECTS the 50-move rule via halfmove_clock): the move
// that preserves the best WDL and converts/resists as fast as possible.
// Used to build a perfect policy TARGET for endgames with <= N pieces, so
// the network learns TECHNIQUE (not just "it's won"). Requires the DTZ
// tables (larger than WDL alone).
// -----------------------------------------------------------------------------

// An optimal move: its 0-63 squares (a1=0) and, for a promotion, the piece
// (as Move::promo: 0 queen, 1 rook, 2 bishop, 3 knight; 0 for any other
// move). Without --underpromotion the engine's promotions are all queens and
// moves are matched by (from,to) alone (see optimal_policy).
struct RootMove { int from = 0; int to = 0; int promo = 0; };

// Probes the DTZ root: fills `out` with the DTZ-OPTIMAL moves (same best WDL
// and same DTZ as Fathom's recommended move), and writes the position's WDL
// value (*wdl) and the optimal DTZ (*dtz, distance in plies). Returns false
// if not probeable / no DTZ tables. Uses st.halfmove_clock as rule50.
bool root_optimal(const BoardState& st, std::vector<RootMove>* out, Wdl* wdl, int* dtz);

// Every root move with the WDL (the side to move's result after it) and the
// DTZ the root probe gives it: e.g. to find the positions where only an
// underpromotion wins. false as root_optimal.
struct RootMoveResult { RootMove move; Wdl wdl = Wdl::Fail; int dtz = 0; };
bool root_moves(const BoardState& st, std::vector<RootMoveResult>* out);

// Converts the optimal moves into a UNIFORM (Move,weight) distribution over
// the LEGAL moves that match them: by (from,to) and, with --underpromotion,
// by the piece too, an underpromotion staying only when the queen on its
// squares is not optimal as well (every winning promotion has DTZ 1: the
// tables cannot prefer the queen). Without the option an optimal
// underpromotion matches the queen promotion on its squares, the only one the
// engine then has (the queen takes on the underpromotion's rating). Returns
// the number of matched moves (0 if none match: the caller can then skip the
// sample). The weights sum to 1.
int optimal_policy(const std::vector<RootMove>& opt, const std::vector<Move>& legal,
                   std::vector<std::pair<Move, float>>* out);

}  // namespace syzygy
