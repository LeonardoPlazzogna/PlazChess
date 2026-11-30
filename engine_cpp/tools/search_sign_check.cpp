// Does the search choose moves that are good for the side to move?
//
// mcts_selfcheck only checks the search's structure (determinism, legality,
// normalized policy). This checks its direction: in a position where the side
// to move can win the opponent's queen for free, a correct PUCT search puts
// most of its visits on the capture. If the backed-up values reached the
// selection step from the wrong point of view, the search would avoid exactly
// the moves its evaluator likes. Instant mate is handled separately by
// check_instant_mate, so no case here is a mate in one.
//
// Runs with MaterialEvaluator (material only, uniform priors) and with the
// cycle-1 HeuristicEvaluator, through both the batched path (leaf_batch_size
// 32, as in self-play) and the one-simulation-at-a-time path.

#include "chess_position.hpp"
#include "engine_init.hpp"
#include "evaluator_material.hpp"
#include "heuristic_evaluator.hpp"
#include "mcts_search.hpp"
#include "mcts_tree.hpp"
#include "san.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static std::string san_of(const std::vector<Move>& history, const Move& m) {
    std::vector<Move> h = history;
    h.push_back(m);
    return san::san_list_from_moves(h).back();
}

// Replays a game given in SAN from the initial position.
static std::vector<Move> replay(const std::vector<std::string>& sans) {
    std::vector<Move> history;
    for (const auto& want : sans) {
        ChessPosition pos;
        pos.reset();
        for (const auto& m : history) pos.push(m);
        auto legal = pos.legal_moves();
        bool found = false;
        for (int i = 0; i < legal.count && !found; i++) {
            Move m = index_to_move(legal.moves[i]);
            if (san_of(history, m) == want) { history.push_back(m); found = true; }
        }
        if (!found) { std::fprintf(stderr, "move %s not legal here\n", want.c_str()); std::exit(2); }
    }
    return history;
}

struct Case {
    const char* name;
    std::vector<std::string> moves;
    std::string best;
};

int main() {
    init_engine_tables();

    const std::vector<Case> cases = {
        {"White can win the queen (1.e4 e6 2.d4 Qg5)", {"e4", "e6", "d4", "Qg5"}, "Bxg5"},
        {"Black can win the queen (1.e4 d5 2.Qg4)", {"e4", "d5", "Qg4"}, "Bxg4"},
    };

    bool all_ok = true;
    for (int batch : {32, 1}) {
        for (int ev_kind = 0; ev_kind < 2; ev_kind++) {
            for (const auto& c : cases) {
                SearchConfig cfg;
                cfg.n_simulations = 400;
                cfg.c_puct = 1.5f;
                cfg.max_depth = 32;
                cfg.pw_c = 3.0f;
                cfg.pw_alpha = 0.5f;
                cfg.root_dirichlet_alpha = 0.0f;
                cfg.root_dirichlet_eps = 0.0f;
                cfg.early_stop_enabled = false;
                cfg.leaf_batch_size = batch;

                MaterialEvaluator material;
                HeuristicEvaluator heuristic(1);
                IEvaluator& ev = ev_kind == 0 ? static_cast<IEvaluator&>(material)
                                              : static_cast<IEvaluator&>(heuristic);

                std::vector<Move> history = replay(c.moves);
                ChessPosition pos;
                pos.reset();
                for (const auto& m : history) pos.push(m);
                MctsTree tree(7);
                auto r = mcts::choose_move(tree, pos, ev, cfg, /*explore=*/false);

                float share = 0.0f;
                for (const auto& [m, p] : r.root_policy_clean)
                    if (san_of(history, m) == c.best) share = p;
                std::string chosen = san_of(history, r.move);
                bool ok = chosen == c.best;
                all_ok = all_ok && ok;
                std::printf("%-9s %-8s batch=%-2d %-44s chose %-6s visits on %s: %5.1f%%  %s\n",
                            ev_kind == 0 ? "material" : "heuristic", "", batch, c.name,
                            chosen.c_str(), c.best.c_str(), 100.0f * share, ok ? "OK" : "FAILED");
            }
        }
    }
    std::printf(all_ok ? "\nThe search prefers the side to move's good moves.\n"
                       : "\nSOME CASES FAILED: the search does not choose the evaluator's best move.\n");
    return all_ok ? 0 : 1;
}
