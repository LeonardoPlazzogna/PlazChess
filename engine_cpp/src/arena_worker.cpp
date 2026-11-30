#include "arena_worker.hpp"
#include "mcts_search.hpp"
#include "policy_targets.hpp"
#include "syzygy.hpp"
#include "untried_pool.hpp"
#include <cstdlib>

ArenaWorker::ArenaWorker(IEvaluator& eval_a, IEvaluator& eval_b, uint64_t tree_rng_seed)
    : eval_a_(eval_a), eval_b_(eval_b), tree_a_(tree_rng_seed), tree_b_(tree_rng_seed ^ 0xD1B54A32D192ED03ULL),
      rng_(tree_rng_seed ^ 0x9E3779B97F4A7C15ULL) {}

namespace {
std::vector<std::pair<Move, float>> policy_priors_arena(IEvaluator& evaluator, const ChessPosition& pos) {
    MCTSNode tmp{};
    evaluator.expand(&tmp, pos);
    std::vector<std::pair<Move, float>> pi;
    pi.reserve(tmp.num_untried);
    for (int i = 0; i < tmp.num_untried; i++) pi.emplace_back(tmp.untried[i].move, tmp.untried[i].prior);
    untried_pool::release(tmp.untried, tmp.capacity_untried);
    return pi;
}
}  // namespace

ArenaWorker::ArenaOutcome ArenaWorker::play_one_game(const ArenaConfig& cfg, uint64_t game_seed) {
    rng_.seed(game_seed);

    game_rules::GameState game;
    game.reset();

    // See the identical comment in SelfPlayWorker::play_one_game: prepare_root()
    // alone isn't enough to detect the game change.
    tree_a_.reset_for_new_game();
    tree_b_.reset_for_new_game();

    std::vector<Move> moves_played;
    long long reused_visits = 0;
    int consec_bad_a = 0, consec_bad_b = 0;
    game_rules::Termination final_term = game_rules::Termination::None;
    int tb_winner_side = 0;  // winner adjudicated by Syzygy in +1/-1/0 (white/black/draw)

    int ply = 0;
    for (; ply < cfg.max_plies; ply++) {
        ChessPosition& pos = game.position();
        if (pos.done()) break;

        int side = pos.current_player();  // +1 white, -1 black
        bool is_a_turn = (side == 1) == cfg.a_plays_white;

        IEvaluator& evaluator = is_a_turn ? eval_a_ : eval_b_;
        MctsTree& tree = is_a_turn ? tree_a_ : tree_b_;
        const SearchConfig& base_cfg = is_a_turn ? cfg.cfg_a : cfg.cfg_b;

        Move mv;
        if (ply < cfg.open_policy_plies) {
            auto priors = policy_priors_arena(evaluator, pos);
            if (priors.empty()) break;
            float tau = policy_targets::tau_schedule_explore(ply + 1);
            mv = policy_targets::sample_policy_move(priors, tau, /*eps=*/0.0f, rng_);
        } else {
            auto res = mcts::choose_move(tree, pos, evaluator, base_cfg, /*explore=*/true, &game.position_counts());
            mv = res.move;
            // Resign on the search's value (resign_on_search, as AlphaGo
            // Zero): the side that has just searched resigns instead of moving.
            if (cfg.resign_enable && cfg.resign_on_search && (ply + 1) >= cfg.resign_after_plies) {
                int& consec = is_a_turn ? consec_bad_a : consec_bad_b;
                consec = (res.root_value < cfg.resign_value) ? consec + 1 : 0;
                if (consec >= cfg.resign_consec_ply) {
                    final_term = game_rules::Termination::Resign;
                    break;
                }
            }
            reused_visits += res.reused_visits;
        }

        // Tree reuse: the other side's tree follows this move too. Its root is
        // the current position (it advanced on its own last move), so at its
        // next turn it keeps what its search explored under this reply.
        if (cfg.reuse_trees) {
            (is_a_turn ? tree_b_ : tree_a_).advance_root(mv);
            if (ply < cfg.open_policy_plies) tree.advance_root(mv);  // the mover did not search
        }

        moves_played.push_back(mv);
        auto step_res = game.step(mv);
        if (step_res.done) {
            final_term = step_res.termination;
            break;
        }

        // TABLEBASE (Syzygy) adjudication — as in SelfPlayWorker: takes
        // priority over resign/quickdraw, exact theoretical result.
        // tb_winner_side is in white/black terms (+1/-1/0), converted to A/B
        // further below.
        if (cfg.use_syzygy) {
            int w;
            if (syzygy::adjudicate(game.position(), &w)) {
                final_term = game_rules::Termination::Tablebase;
                tb_winner_side = w;
                break;
            }
        }

        // Resign — separate counters for A and B, same threshold/logic as
        // SelfPlayWorker, applied to whoever just
        // received the move (game.position().current_player() after the step).
        if (cfg.resign_enable && !cfg.resign_on_search && (ply + 1) >= cfg.resign_after_plies) {
            int mover_side = game.position().current_player();
            bool a_to_move = (mover_side == 1) == cfg.a_plays_white;
            IEvaluator& eval_for_resign = a_to_move ? eval_a_ : eval_b_;
            float v_eval_pov = eval_for_resign.evaluate(game.position(), mover_side);

            int& consec = a_to_move ? consec_bad_a : consec_bad_b;
            if (v_eval_pov < cfg.resign_value) {
                consec++;
            } else {
                consec = 0;
            }
            if (consec >= cfg.resign_consec_ply) {
                final_term = game_rules::Termination::Resign;
                break;
            }
        }

        if (cfg.quickdraw_halfmoves > 0 && game.position().halfmove_clock() >= cfg.quickdraw_halfmoves) {
            final_term = game_rules::Termination::Quickdraw;
            break;
        }
    }

    // As in SelfPlayWorker: loop exhausted == ply limit, distinct from the
    // defensive breaks that leave None.
    if (final_term == game_rules::Termination::None && ply >= cfg.max_plies)
        final_term = game_rules::Termination::PlyLimit;

    ArenaOutcome out;
    out.termination = final_term;
    out.ply_count = game.ply_count();
    out.moves = std::move(moves_played);
    out.reused_visits = reused_visits;

    if (final_term == game_rules::Termination::Checkmate || final_term == game_rules::Termination::Resign) {
        int winner_side = -game.position().current_player();  // +1/-1
        bool a_won = (winner_side == 1) == cfg.a_plays_white;
        out.result = a_won ? 1 : -1;
    } else if (final_term == game_rules::Termination::Tablebase) {
        // Exact theoretical result: convert the white/black winner to A/B.
        out.result = (tb_winner_side == 0) ? 0
                     : (((tb_winner_side == 1) == cfg.a_plays_white) ? 1 : -1);
    } else {
        out.result = 0;  // draw (stalemate/repetition/50-move/quickdraw/ply limit)
    }

    return out;
}
