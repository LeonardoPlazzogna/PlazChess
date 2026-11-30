#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "evaluator.hpp"
#include "game_rules.hpp"
#include "mcts_tree.hpp"
#include "uci_engine.hpp"

// One game between the network, with its search, and a UCI engine (Stockfish
// at a set strength), from a given opening: the long run's measure against a
// fixed external scale. Standard rules, nothing adjudicated by the network:
// no resignation and no quick draw; the tablebases adjudicate when loaded and
// the ply limit is a draw.
class UciMatchWorker {
public:
    struct Config {
        SearchConfig search;  // the network's search (temperature 0: its best move)
        std::string go_args = "nodes 150000";
        int max_plies = 300;
        bool use_syzygy = false;
    };
    struct Outcome {
        int result = 0;           // +1 the network won, -1 it lost, 0 draw
        bool error = false;       // the engine failed or played an illegal move: no result
        std::string error_text;
        // the UCI engine's underpromotions: played as queen promotions
        // without --underpromotion, as they are with it
        int underpromotions = 0;
        game_rules::Termination termination = game_rules::Termination::None;
        std::vector<Move> moves;
    };

    UciMatchWorker(IEvaluator& eval, UciEngine& engine, uint64_t tree_rng_seed);
    Outcome play_one_game(const Config& cfg, const std::vector<Move>& opening, bool net_white);

    // UCI text of move m in pos: "e2e4", or "e7e8q" / "e7e8n" for a
    // promotion, with its piece.
    static std::string uci_text(const ChessPosition& pos, const Move& m);
    // The move of a UCI text: "e2e4", "e7e8n". With --underpromotion the
    // promotion letter gives the piece (another letter: false); without, the
    // letter is not read and a promotion is a queen.
    static bool parse_uci_move(const std::string& s, Move* m);
    static bool is_legal(const ChessPosition& pos, const Move& m);

private:
    IEvaluator& eval_;
    UciEngine& engine_;
    MctsTree tree_;
};
