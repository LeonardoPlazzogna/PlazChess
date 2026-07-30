#include "selfplay_worker.hpp"
#include "encoder.hpp"
#include "mcts_search.hpp"
#include "opening_book.hpp"
#include "policy_targets.hpp"
#include "syzygy.hpp"
#include "untried_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "feature_config.hpp"

SelfPlayWorker::SelfPlayWorker(IEvaluator& evaluator, uint64_t tree_rng_seed)
    : evaluator_(evaluator), tree_(tree_rng_seed), rng_(tree_rng_seed ^ 0x9E3779B97F4A7C15ULL) {}

namespace {

// Extracts priors from the current position's legal moves via
// IEvaluator::expand on a temporary node — used for "policy" mode
// (equivalent to PolicyOnlyAgent, which calls policy_fn(env) directly).
std::vector<std::pair<Move, float>> policy_priors(IEvaluator& evaluator, const ChessPosition& pos) {
    MCTSNode tmp{};
    evaluator.expand(&tmp, pos);
    std::vector<std::pair<Move, float>> pi;
    pi.reserve(tmp.num_untried);
    for (int i = 0; i < tmp.num_untried; i++) pi.emplace_back(tmp.untried[i].move, tmp.untried[i].prior);
    // untried_pool::release, not a direct free(): expand() now allocates via
    // untried_pool::alloc, an unpaired free() would work (the underlying
    // block is still malloc'd) but would lose the pool reuse on every call
    // to this function ("policy-only" mode).
    untried_pool::release(tmp.untried, tmp.capacity_untried);
    return pi;
}

bool is_ep_capture(const ChessPosition& pos, const Move& m, int8_t piece) {
    int ap = std::abs(piece);
    if (ap != 1) return false;
    int ts = m.tr * 8 + m.tc;
    return ts == pos.ep_square_idx() && m.fc != m.tc;
}

}  // namespace

SelfPlayWorker::GameOutcome SelfPlayWorker::play_one_game(const PlayConfig& cfg, uint64_t game_seed) {
    rng_.seed(game_seed);

    game_rules::GameState game;
    game.reset();

    // ALWAYS discards the previous game's tree: prepare_root() alone (called
    // inside choose_move) isn't enough, because it only compares the root
    // player, which can coincidentally match that of the new game (bug fixed
    // during the rewrite — see the comment on MctsTree::reset_for_new_game).
    tree_.reset_for_new_game();

    // Opening book selection (probabilistic, same logic as
    // the prototype): if selected, the game follows that line
    // until it runs out or book_plies is exceeded.
    const std::vector<Move>* book_line = nullptr;
    if (cfg.use_opening_book && cfg.book_plies > 0) {
        std::uniform_real_distribution<float> prob01(0.0f, 1.0f);
        if (prob01(rng_) < cfg.book_prob) {
            const auto& lines = opening_book::lines();
            std::uniform_int_distribution<size_t> line_dist(0, lines.size() - 1);
            book_line = &lines[line_dist(rng_)];
        }
    }

    // FIXED INEFFICIENCY: pf_list/pd_list used to be vector<vector<float>> —
    // a vector<float> individually heap-allocated for EVERY recorded move
    // (up to max_plies times per game), then copied wholesale into the final
    // flat layout at the end of the game. Here flat buffers are used,
    // pre-reserved to cfg.max_plies, which covers the main game loop — the
    // DTZ rescoring below can append up to syzygy_rescore_plies+1 further
    // endgame samples, so this is a lower bound, not a hard cap. No
    // allocation per move: writes go directly into the next slice.
    std::vector<float> states_flat;  // [n_recorded, INPUT_PLANES, 8, 8]
    std::vector<int8_t> players;
    std::vector<int> sample_plies;   // game ply of each sample (for the moves-left target)
    std::vector<float> pf_flat;  // [n_recorded, 64]
    std::vector<float> pd_flat;  // [n_recorded, 64, 64]
    std::vector<int> interesting_indices;
    states_flat.reserve(static_cast<size_t>(cfg.max_plies) * feature::FEATURE_SIZE);
    players.reserve(static_cast<size_t>(cfg.max_plies));
    sample_plies.reserve(static_cast<size_t>(cfg.max_plies));
    pf_flat.reserve(static_cast<size_t>(cfg.max_plies) * 64);
    pd_flat.reserve(static_cast<size_t>(cfg.max_plies) * 64 * 64);

    int consec_bad = 0;
    game_rules::Termination final_term = game_rules::Termination::None;
    int tb_winner = 0;  // winner adjudicated by Syzygy (valid if final_term==Tablebase)
    int mlh_final_ply = -1;  // TB truncation ply: "real end" for pre-endgame moves-left (-1 = not truncated)
    std::vector<std::pair<size_t, int>> tb_m_overrides;  // (endgame sample index, DTZ) for M override
    std::vector<Move> moves_played;

    // Records an ENDGAME sample (part 2, DTZ rescoring): same X/PF/PD
    // construction as normal samples (canonicalization + label smoothing),
    // but with policy = DTZ-optimal distribution. Returns the index of the
    // added sample.
    auto record_endgame_sample = [&](const ChessPosition& p, std::vector<std::pair<Move, float>> pi,
                                     int at_ply) -> size_t {
        bool canon_flip = (p.state().side_to_move == 1);
        size_t base_x = states_flat.size();
        states_flat.resize(base_x + feature::FEATURE_SIZE);
        encoder::encode_position_stm(
            p, reinterpret_cast<std::array<float, feature::FEATURE_SIZE>*>(states_flat.data() + base_x));
        players.push_back(static_cast<int8_t>(p.current_player()));
        sample_plies.push_back(at_ply);
        policy_targets::apply_label_smoothing(&pi, cfg.policy_smooth_eps);
        size_t base_pf = pf_flat.size();
        size_t base_pd = pd_flat.size();
        pf_flat.resize(base_pf + 64);
        pd_flat.resize(base_pd + 64 * 64);
        policy_targets::build_pf_pd(pi, pf_flat.data() + base_pf, pd_flat.data() + base_pd, canon_flip);
        return players.size() - 1;
    };

    int ply = 0;
    for (; ply < cfg.max_plies; ply++) {
        ChessPosition& pos = game.position();
        if (pos.done()) break;  // safety net, shouldn't happen (GameState::step already signals earlier)

        Move mv;
        std::vector<std::pair<Move, float>> pi_clean;  // training target BEFORE temperature/eps

        bool use_book_here = book_line != nullptr && ply < cfg.book_plies &&
                              ply < static_cast<int>(book_line->size());
        bool use_policy_only = !cfg.use_mcts || (ply < cfg.open_policy_plies);

        if (use_book_here) {
            mv = (*book_line)[ply];
            pi_clean = {{mv, 1.0f}};
        } else if (use_policy_only) {
            auto priors = policy_priors(evaluator_, pos);
            if (priors.empty()) break;  // no legal moves: the game is already over
            pi_clean = priors;          // "clean" target = raw priors, like PolicyOnlyAgent._last_clean_pi
            float tau = policy_targets::tau_schedule_explore(ply + 1);
            mv = policy_targets::sample_policy_move(priors, tau, cfg.policy_eps, rng_);
        } else {
            SearchConfig ply_cfg = cfg.mcts_cfg;
            ply_cfg.policy_temperature = policy_targets::tau_schedule_explore(ply + 1);
            auto res = mcts::choose_move(tree_, pos, evaluator_, ply_cfg, /*explore=*/true, &game.position_counts());
            mv = res.move;
            pi_clean = res.root_policy_clean;
            if (pi_clean.empty()) break;  // instant_mate already handled inside choose_move with one-hot
        }

        moves_played.push_back(mv);

        // "Interesting": capture/promotion/hmc<40, before playing the move
        // as in the prototype.
        bool record_this = pos.halfmove_clock() < cfg.skip_late_shuffle_threshold;
        bool is_interesting = false;
        if (record_this) {
            auto board = pos.board();
            int8_t piece = board[mv.fr][mv.fc];
            int8_t target = board[mv.tr][mv.tc];
            int ap = std::abs(piece);
            bool is_promo = (ap == 1) && ((piece > 0 && mv.tr == 7) || (piece < 0 && mv.tr == 0));
            bool is_capture = (target != 0 && static_cast<int>(target) * static_cast<int>(piece) < 0) ||
                               is_ep_capture(pos, mv, piece);
            int hmc = pos.halfmove_clock();
            is_interesting = is_promo || is_capture || (hmc < 40);
        }

        if (record_this) {
            // The reserve() above covers cfg.max_plies entries, so in the
            // main loop this resize() does not reallocate. In any case the
            // data() pointer is taken AFTER the resize, so it stays valid for
            // the whole call to encode_position_stm/build_pf_pd — same
            // pattern already used by inference_evaluator.cpp, which writes
            // the encoding straight into the InferenceRequest buffer without
            // going through a temporary std::array.
            // Perspective canonicalization (consistent across board and
            // moves): X and PF/PD are recorded from the side-to-move's point
            // of view, so the network trained on this data sees the same
            // frame it will use at inference. flip = Black to move (must
            // match encode_position_stm and the policy gather at inference).
            bool canon_flip = (pos.state().side_to_move == 1);
            size_t base_x = states_flat.size();
            states_flat.resize(base_x + feature::FEATURE_SIZE);
            encoder::encode_position_stm(pos,
                                          reinterpret_cast<std::array<float, feature::FEATURE_SIZE>*>(states_flat.data() + base_x));
            players.push_back(static_cast<int8_t>(pos.current_player()));
            sample_plies.push_back(ply);  // for the moves-left target

            auto pi_smoothed = pi_clean;
            policy_targets::apply_label_smoothing(&pi_smoothed, cfg.policy_smooth_eps);
            size_t base_pf = pf_flat.size();
            size_t base_pd = pd_flat.size();
            pf_flat.resize(base_pf + 64);
            pd_flat.resize(base_pd + 64 * 64);
            policy_targets::build_pf_pd(pi_smoothed, pf_flat.data() + base_pf, pd_flat.data() + base_pd, canon_flip);
        }

        auto step_res = game.step(mv);

        if (record_this && !step_res.done) {
            // check after the move -> still "interesting"
            if (game.position().in_check(game.position().current_player())) is_interesting = true;
        }
        if (record_this && is_interesting) interesting_indices.push_back(static_cast<int>(players.size()) - 1);

        if (step_res.done) {
            final_term = step_res.termination;
            break;
        }

        // TABLEBASE (Syzygy) adjudication — after the move, on the resulting
        // position. If the game has entered the tables' domain (<= N
        // pieces, no castling), the exact THEORETICAL result closes the
        // game. Takes priority over resign (heuristic) and quickdraw: it's
        // game truth, not an estimate. No-op if the tables aren't loaded.
        if (cfg.use_syzygy) {
            int w;
            if (syzygy::adjudicate(game.position(), &w)) {
                final_term = game_rules::Termination::Tablebase;
                tb_winner = w;
                mlh_final_ply = game.ply_count();  // truncation: "real" end for the pre-endgame moves-left

                // PART 2 (DTZ rescoring): records ENDGAME samples with
                // perfect policy, playing the DTZ-optimal line for <=
                // syzygy_rescore_plies plies. No-op if the DTZ tables aren't
                // present (root_optimal->false).
                if (cfg.syzygy_rescore) {
                    for (int k = 0; k <= cfg.syzygy_rescore_plies; k++) {
                        ChessPosition& ep = game.position();
                        std::vector<syzygy::RootMove> opt;
                        syzygy::Wdl wdl;
                        int dtz = 0;
                        if (!syzygy::root_optimal(ep.state(), &opt, &wdl, &dtz)) break;

                        auto legal = ep.legal_moves();
                        std::vector<Move> legal_vec;
                        legal_vec.reserve(legal.count);
                        for (int i = 0; i < legal.count; i++) legal_vec.push_back(index_to_move(legal.moves[i]));

                        std::vector<std::pair<Move, float>> pi;
                        if (syzygy::optimal_policy(opt, legal_vec, &pi) == 0) break;  // optimal not representable

                        size_t idx = record_endgame_sample(ep, pi, game.ply_count());
                        interesting_indices.push_back(static_cast<int>(idx));
                        tb_m_overrides.emplace_back(idx, dtz);  // M = DTZ (exact endgame moves-left)

                        if (k == cfg.syzygy_rescore_plies) break;  // last sample: don't advance
                        moves_played.push_back(pi[0].first);        // play the optimal move (full PGN)
                        auto step2 = game.step(pi[0].first);
                        if (step2.done) break;                      // checkmate/stalemate reached
                    }
                }
                break;
            }
        }

        // Resign — after the move, evaluation from the point of view of
        // whoever must move now.
        if (cfg.resign_enable && (ply + 1) >= cfg.resign_after_plies) {
            float v_eval_pov = evaluator_.evaluate(game.position(), game.position().current_player());
            if (v_eval_pov < cfg.resign_value) {
                consec_bad++;
            } else {
                consec_bad = 0;
            }
            if (consec_bad >= cfg.resign_consec_ply) {
                final_term = game_rules::Termination::Resign;
                break;
            }
        }

        // Quickdraw
        if (cfg.quickdraw_halfmoves > 0 && game.position().halfmove_clock() >= cfg.quickdraw_halfmoves) {
            final_term = game_rules::Termination::Quickdraw;
            break;
        }
    }

    // Loop exhausted without any termination firing: that IS the ply limit.
    // Leaving None here would make it indistinguishable from the defensive
    // breaks above, which must stay visible as anomalies.
    if (final_term == game_rules::Termination::None && ply >= cfg.max_plies)
        final_term = game_rules::Termination::PlyLimit;

    // --- Winner + Z computation (compute_z_labels) ---
    int winner = 0;
    if (final_term == game_rules::Termination::Checkmate || final_term == game_rules::Termination::Resign) {
        winner = -game.position().current_player();
    } else if (final_term == game_rules::Termination::Tablebase) {
        // Exact theoretical result already computed by the probe (from the
        // point of view of whoever was to move in the adjudicated position).
        winner = tb_winner;
    }
    std::vector<float> z_all = policy_targets::compute_z_labels(winner, players, cfg.draw_penalty);

    // --- Moves-left target: plies remaining from each sample to the end of the game ---
    // If the game was truncated by TB, the "real end" for PRE-endgame
    // samples is the truncation point (mlh_final_ply), NOT the end of the
    // DTZ rollout (which adds synthetic plies to game.ply_count()). ENDGAME
    // samples have M overwritten with the exact DTZ (tb_m_overrides) right below.
    int final_ply = (mlh_final_ply >= 0) ? mlh_final_ply : game.ply_count();
    std::vector<float> m_all(players.size());
    for (size_t i = 0; i < players.size(); i++)
        m_all[i] = static_cast<float>(final_ply - sample_plies[i]);
    for (const auto& ov : tb_m_overrides)
        if (ov.first < m_all.size()) m_all[ov.first] = static_cast<float>(ov.second);

    // --- Sub-sampling to MAX_SAMPLES_PER_GAME ---
    int n = static_cast<int>(players.size());
    bool subsampled = cfg.max_samples_per_game > 0 && n > cfg.max_samples_per_game;
    std::vector<int> sel;
    if (subsampled) {
        int tail_keep = std::min(16, n);
        int opening_keep = std::min(8, n);

        std::vector<bool> seen(n, false);
        std::vector<int> base;
        auto add_all = [&](auto begin, auto end) {
            for (auto it = begin; it != end; ++it) {
                int i = *it;
                if (i >= 0 && i < n && !seen[i]) {
                    seen[i] = true;
                    base.push_back(i);
                }
            }
        };
        std::vector<int> prefix(opening_keep);
        for (int i = 0; i < opening_keep; i++) prefix[i] = i;
        std::vector<int> tail;
        for (int i = std::max(0, n - tail_keep); i < n; i++) tail.push_back(i);

        add_all(prefix.begin(), prefix.end());
        add_all(interesting_indices.begin(), interesting_indices.end());
        add_all(tail.begin(), tail.end());
        std::sort(base.begin(), base.end());

        int need = cfg.max_samples_per_game - static_cast<int>(base.size());
        if (need > 0) {
            std::vector<int> pool;
            for (int i = 0; i < n; i++)
                if (!seen[i]) pool.push_back(i);
            int take = std::min(need, static_cast<int>(pool.size()));
            for (int k = 0; k < take; k++) {
                double t = (take <= 1) ? 0.0 : (static_cast<double>(k) * (pool.size() - 1)) / static_cast<double>(take - 1);
                int idx = static_cast<int>(t);  // truncation, like .astype(int64) on np.linspace
                base.push_back(pool[idx]);
            }
        }

        std::sort(base.begin(), base.end());
        if (static_cast<int>(base.size()) > cfg.max_samples_per_game) base.resize(cfg.max_samples_per_game);
        sel = std::move(base);
    } else {
        sel.resize(n);
        for (int i = 0; i < n; i++) sel[i] = i;
    }

    // --- Final GameArrays construction ---
    GameOutcome out;
    out.termination = final_term;
    out.winner = winner;
    out.ply_count = game.ply_count();
    out.moves = std::move(moves_played);

    int m = static_cast<int>(sel.size());
    out.arrays.n = m;

    // FIXED INEFFICIENCY: previously a fresh final layout was always
    // allocated and every selected sample was copied from
    // states/pf_list/pd_list — a double in-memory representation of the
    // entire game. In the common case (no sub-sampling: the game has fewer
    // recorded plies than the max_samples_per_game cap) sel is the identity
    // 0..n-1, so the already-built flat buffers are moved directly instead
    // of being re-copied sample by sample.
    if (!subsampled) {
        out.arrays.X = std::move(states_flat);
        out.arrays.PF = std::move(pf_flat);
        out.arrays.PD = std::move(pd_flat);
        out.arrays.Z = std::move(z_all);
        out.arrays.M = std::move(m_all);
    } else {
        out.arrays.X.resize(static_cast<size_t>(m) * feature::FEATURE_SIZE);
        out.arrays.Z.resize(m);
        out.arrays.PF.resize(static_cast<size_t>(m) * 64);
        out.arrays.PD.resize(static_cast<size_t>(m) * 64 * 64);
        out.arrays.M.resize(m);

        for (int j = 0; j < m; j++) {
            int i = sel[j];
            std::copy(states_flat.begin() + static_cast<size_t>(i) * feature::FEATURE_SIZE,
                      states_flat.begin() + static_cast<size_t>(i + 1) * feature::FEATURE_SIZE,
                      out.arrays.X.begin() + static_cast<size_t>(j) * feature::FEATURE_SIZE);
            out.arrays.Z[j] = z_all[i];
            out.arrays.M[j] = m_all[i];
            std::copy(pf_flat.begin() + static_cast<size_t>(i) * 64, pf_flat.begin() + static_cast<size_t>(i + 1) * 64,
                      out.arrays.PF.begin() + static_cast<size_t>(j) * 64);
            std::copy(pd_flat.begin() + static_cast<size_t>(i) * 64 * 64,
                      pd_flat.begin() + static_cast<size_t>(i + 1) * 64 * 64,
                      out.arrays.PD.begin() + static_cast<size_t>(j) * 64 * 64);
        }
    }

    return out;
}
