#pragma once
#include <cstdint>
#include <limits>
#include <random>
#include "dataset_writer.hpp"
#include "evaluator.hpp"
#include "game_rules.hpp"
#include "mcts_tree.hpp"

// One full self-play game, from the starting position (or an opening-book
// line) to natural termination/resign/quickdraw/ply limit, building the
// PF/PD/Z targets and the final subsampling.
//
// ONE INSTANCE PER self-play THREAD — owns its own MctsTree (reused across
// games, never recreated) and receives a shared IEvaluator
// (InferenceEngineEvaluator in production), like MctsTree/ChessPosition.
class SelfPlayWorker {
public:
    struct PlayConfig {
        SearchConfig mcts_cfg;   // n_simulations/c_puct/pw_*/root_dirichlet_*/... resolved by the conductor for the current cycle
        bool use_mcts = true;    // false = fully "policy" game (moves from the priors, no search)
        int max_plies = 200;                 // MAX_PLIES
        int open_policy_plies = 8;           // OPEN_POLICY_PLIES_EXPLORE: first N plies use policy only, even in MCTS mode
        bool use_opening_book = true;        // USE_OPENING_BOOK
        int book_plies = 12;                 // BOOK_PLIES
        float book_prob = 0.6f;              // BOOK_PROB
        // -1: a book game leaves the book after min(book_plies, line length)
        // plies, as always. >= 0: at a ply drawn uniformly between
        // min(book_min_plies, that) and that, so the search also plays from
        // the middle of known lines (and may find their continuation).
        int book_min_plies = -1;
        int quickdraw_halfmoves = 120;       // EXPLORE_QUICKDRAW_HALFMOVES (phase-dependent)
        bool resign_enable = false;          // (phase!=EXPLORE) || (cycle>6)
        int resign_after_plies = 24;         // RESIGN_AFTER_PLIES
        float resign_value = -0.90f;         // RESIGN_VALUE
        int resign_consec_ply = 8;           // RESIGN_CONSEC_PLY
        // false: a raw network evaluation of the position after each move
        // (one extra network call per ply); true: the root value of the
        // side's own search (ChooseMoveResult::root_value), as AlphaGo Zero.
        bool resign_on_search = false;
        // Fraction of games played with resignation disabled (AlphaZero's
        // calibration games): there a side that meets the resign condition
        // plays on, and the game reports whether resigning would have been
        // wrong (see GameOutcome::would_resign).
        float resign_disable_prob = 0.0f;
        float draw_penalty = 0.12f;          // get_draw_penalty(cycle)
        float policy_smooth_eps = 0.03f;     // POLICY_SMOOTH_EPS
        float policy_eps = 0.01f;            // EXPLORE_POLICY_EPS (epsilon-greedy noise in "policy" mode)
        int max_samples_per_game = 180;      // MAX_SAMPLES_PER_GAME
        int skip_late_shuffle_threshold = 70; // SKIP_LATE_SHUFFLE_THRESHOLD
        // Adjudication via Syzygy tablebases: if true and the tables are
        // loaded (syzygy::available()), the game is closed with the
        // theoretical result as soon as it enters the tables' domain (<= N
        // pieces). Set by main.cpp only if --syzygy-path was loaded
        // successfully.
        bool use_syzygy = false;
        // PART 2 — policy rescoring with DTZ: if true (and the DTZ tables are
        // present), upon entering the TB domain it records ENDGAME samples
        // with a PERFECT policy (DTZ-optimal moves) + WDL value +
        // moves-left=DTZ, playing the optimal line for up to
        // syzygy_rescore_plies plies. Teaches endgame TECHNIQUE, not just
        // "it's won". Requires the DTZ tables (larger than WDL alone).
        bool syzygy_rescore = false;
        int syzygy_rescore_plies = 8;  // how many endgame samples (0 = entry point only)
        // Searched moves after this many plies are the most visited ones
        // (temperature 0); 0 = the temperature schedule to the end.
        int temp_zero_after_ply = 0;
    };

    struct GameOutcome {
        dataset_writer::GameArrays arrays;
        game_rules::Termination termination = game_rules::Termination::None;
        int winner = 0;  // +1/-1/0
        bool resign_check = false;  // played with resignation disabled (resign_disable_prob)
        int would_resign = 0;       // there: side (+1/-1) that first met the resign condition, else 0
        // Calibration games only, per side (0 = White, 1 = Black): the lowest,
        // over every run of resign_consec_ply consecutive own evaluations, of
        // the largest value in the run. The side would have resigned at any
        // resign_value above it; +inf if no run was completed. The conductor
        // chooses the next cycle's threshold from these (adaptive resignation).
        float resign_floor[2] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
        int ply_count = 0;
        std::vector<Move> moves;  // moves played in order, for pgn::build_pgn
        // Searched moves at temperature 0, and how many searched moves were not
        // the most visited child, at temperature 0 and above it (checks).
        int greedy_plies = 0, greedy_off_most_visited = 0, sampled_off_most_visited = 0;
        // Book games: the plies played from the book (-1: no book). When the
        // game left its line before the end, whether the move the engine
        // rated best right there (most visited, or highest prior without a
        // search) was the line's next move.
        int book_exit = -1;
        bool book_left_early = false, book_theory_top = false;
    };

    SelfPlayWorker(IEvaluator& evaluator, uint64_t tree_rng_seed);

    GameOutcome play_one_game(const PlayConfig& cfg, uint64_t game_seed);

private:
    IEvaluator& evaluator_;
    MctsTree tree_;
    std::mt19937 rng_;
};
