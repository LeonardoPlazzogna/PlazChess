#include "heuristic_evaluator.hpp"
#include "encoder.hpp"
#include "heuristic_tables.hpp"
#include "movegen.hpp"
#include "untried_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "feature_config.hpp"

using Board8x8 = std::array<std::array<int8_t, 8>, 8>;

namespace {

// An underpromotion (only with --underpromotion) gets a small share of what
// the same move scores as a queen: the knight, the one that can give a check
// or a fork the queen cannot, more than the rook and the bishop. Without
// the option every promotion is a queen.
constexpr float UNDERPROMOTION_SHARE[4] = {1.0f, 0.02f, 0.01f, 0.05f};  // Q, R, B, N

float with_piece_share(const Move& m, float prior) {
    return m.promo != PROMO_QUEEN ? prior * UNDERPROMOTION_SHARE[m.promo] : prior;
}

// Lowest-value piece of `side` that attacks (tr,tc). 0.0 if no attacker.
float cheapest_attacker(const Board8x8& board, int tr, int tc, int side) {
    int pr = (side == 1) ? tr - 1 : tr + 1;
    if (pr >= 0 && pr < 8) {
        for (int dc : {-1, 1}) {
            int pc = tc + dc;
            if (pc < 0 || pc > 7) continue;
            int8_t p = board[pr][pc];
            if ((side == 1 && p == 1) || (side == -1 && p == -1)) return heuristic_tables::W_SEE[1];
        }
    }

    bool found = false;
    float best = 0.0f;
    auto consider = [&](float v) {
        if (!found || v < best) { best = v; found = true; }
    };

    static const int kdr[] = {1, 1, 2, 2, -1, -1, -2, -2};
    static const int kdc[] = {2, -2, 1, -1, 2, -2, 1, -1};
    for (int i = 0; i < 8; i++) {
        int r = tr + kdr[i], c = tc + kdc[i];
        if (r < 0 || r > 7 || c < 0 || c > 7) continue;
        int8_t p = board[r][c];
        if ((side == 1 && p == 2) || (side == -1 && p == -2)) consider(heuristic_tables::W_SEE[2]);
    }

    static const int diag_dr[] = {1, 1, -1, -1}, diag_dc[] = {1, -1, 1, -1};
    for (int d = 0; d < 4; d++) {
        int r = tr + diag_dr[d], c = tc + diag_dc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            int8_t p = board[r][c];
            if (p != 0) {
                int ap = std::abs(static_cast<int>(p));
                bool own = (side == 1 && p > 0) || (side == -1 && p < 0);
                if (own && (ap == 3 || ap == 5)) consider(heuristic_tables::W_SEE[ap]);
                break;
            }
            r += diag_dr[d]; c += diag_dc[d];
        }
    }
    static const int ortho_dr[] = {1, -1, 0, 0}, ortho_dc[] = {0, 0, 1, -1};
    for (int d = 0; d < 4; d++) {
        int r = tr + ortho_dr[d], c = tc + ortho_dc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            int8_t p = board[r][c];
            if (p != 0) {
                int ap = std::abs(static_cast<int>(p));
                bool own = (side == 1 && p > 0) || (side == -1 && p < 0);
                if (own && (ap == 4 || ap == 5)) consider(heuristic_tables::W_SEE[ap]);
                break;
            }
            r += ortho_dr[d]; c += ortho_dc[d];
        }
    }

    for (int dr = -1; dr <= 1; dr++) {
        for (int dc = -1; dc <= 1; dc++) {
            if (dr == 0 && dc == 0) continue;
            int r = tr + dr, c = tc + dc;
            if (r < 0 || r > 7 || c < 0 || c > 7) continue;
            int8_t p = board[r][c];
            if ((side == 1 && p == 6) || (side == -1 && p == -6)) consider(heuristic_tables::W_SEE[6]);
        }
    }

    return found ? best : 0.0f;
}

// Geometric check (doesn't handle discovered checks): whether a `piece_type`
// piece (of `side`) placed at (tr,tc) attacks the enemy king at (kr,kc).
bool gives_check_approx(const Board8x8& board, int tr, int tc, int piece_type, int side, int kr, int kc) {
    int dr = kr - tr, dc = kc - tc;
    if (piece_type == 1) return std::abs(dc) == 1 && dr == side;
    if (piece_type == 2) {
        int adr = std::abs(dr), adc = std::abs(dc);
        return (adr == 1 && adc == 2) || (adr == 2 && adc == 1);
    }
    if (piece_type == 6) return false;  // kings never touch each other

    bool diag = (std::abs(dr) == std::abs(dc)) && dr != 0;
    bool ortho = (dr == 0) != (dc == 0);
    bool can_diag = (piece_type == 3 || piece_type == 5);
    bool can_ortho = (piece_type == 4 || piece_type == 5);
    if (!((diag && can_diag) || (ortho && can_ortho))) return false;

    int stepr = (dr > 0) - (dr < 0), stepc = (dc > 0) - (dc < 0);
    int r = tr + stepr, c = tc + stepc;
    while (r != kr || c != kc) {
        if (board[r][c] != 0) return false;
        r += stepr; c += stepc;
    }
    return true;
}

// Penalty for threats near the king of `side`.
float king_safety_penalty(const Board8x8& board, int side) {
    int kr = -1, kc = -1;
    for (int r = 0; r < 8 && kr < 0; r++)
        for (int c = 0; c < 8; c++)
            if (board[r][c] == static_cast<int8_t>(6 * side)) { kr = r; kc = c; break; }
    if (kr < 0) return 0.0f;

    float threat = 0.0f;
    for (int dr = -2; dr <= 2; dr++) {
        for (int dc = -2; dc <= 2; dc++) {
            int r = kr + dr, c = kc + dc;
            if (r < 0 || r > 7 || c < 0 || c > 7) continue;
            int8_t p = board[r][c];
            if (p == 0) continue;
            bool enemy = (side == 1 && p < 0) || (side == -1 && p > 0);
            if (!enemy) continue;
            int ap = std::abs(static_cast<int>(p));
            threat += (ap >= 4) ? 2.0f : 1.0f;
        }
    }
    return -std::min(0.30f, threat * 0.04f);
}

// Material balance from White's point of view (W_MATERIAL).
float material_white(const Board8x8& board) {
    float score = 0.0f;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int8_t p = board[r][c];
            if (p == 0) continue;
            int ap = std::abs(static_cast<int>(p));
            score += (p > 0 ? 1.0f : -1.0f) * heuristic_tables::W_MATERIAL[ap];
        }
    }
    return std::clamp(score / 39.0f, -1.0f, 1.0f);
}

// Mobility of `side` on the current position, without altering pos
// (side_to_move forced only on the local BoardState copy).
int mobility_score(const BoardState& st, int side) {
    BoardState copy = st;
    copy.side_to_move = (side == 1) ? 0 : 1;
    return movegen::generate_legal_moves(copy).count;
}

// Whether the side to move has a mate in one.
bool exists_mate_in_one(const ChessPosition& pos) {
    ChessPosition scratch = pos;
    auto legal = scratch.legal_moves();
    for (int i = 0; i < legal.count; i++) {
        Move m = index_to_move(legal.moves[i]);
        scratch.push(m);
        bool mate = !scratch.has_legal_moves() && scratch.in_check(scratch.current_player());
        scratch.pop();
        if (mate) return true;
    }
    return false;
}

}  // namespace

namespace heuristic {

std::vector<std::pair<Move, float>> heuristic_policy_push(const ChessPosition& pos, int cycle) {
    float decay = std::pow(0.85f, static_cast<float>(std::max(0, cycle - 1)));
    auto legal = pos.legal_moves();

    std::vector<std::pair<Move, float>> priors;
    priors.reserve(legal.count);

    if (decay < 0.01f) {
        // Decay below 0.01: uniform priors (an underpromotion keeps its share).
        for (int i = 0; i < legal.count; i++) {
            Move m = index_to_move(legal.moves[i]);
            priors.emplace_back(m, with_piece_share(m, 1.0f));
        }
        return priors;
    }

    auto board = pos.board();
    int side = pos.current_player();

    int ekr = -1, ekc = -1;
    for (int r = 0; r < 8 && ekr < 0; r++)
        for (int c = 0; c < 8; c++)
            if (board[r][c] == static_cast<int8_t>(-6 * side)) { ekr = r; ekc = c; break; }

    for (int i = 0; i < legal.count; i++) {
        Move m = index_to_move(legal.moves[i]);
        int fr = m.fr, fc = m.fc, tr = m.tr, tc = m.tc;
        int8_t piece = board[fr][fc];
        int8_t target = board[tr][tc];
        int ap = std::abs(static_cast<int>(piece));

        float s = 1.0f;

        // 1. Capture (MVV-LVA)
        if (target != 0) {
            float gain = heuristic_tables::W_MOVE[std::abs(static_cast<int>(target))] - 0.1f * heuristic_tables::W_MOVE[ap];
            if (gain > 0.0f) s += (2.0f + gain) * decay;
        }

        // 2. SEE one-reply (not for pawns/king)
        if (ap != 1 && ap != 6) {
            float enemy_min = cheapest_attacker(board, tr, tc, -side);
            if (enemy_min > 0.0f) {
                float mover_val = heuristic_tables::W_SEE[ap];
                if (target != 0) {
                    float cap_val = heuristic_tables::W_SEE[std::abs(static_cast<int>(target))];
                    float see_net = cap_val - mover_val;
                    if (see_net < 0.0f && enemy_min <= mover_val) s += see_net * 1.5f * decay;
                } else {
                    if (enemy_min <= mover_val) s -= (mover_val - enemy_min) * 0.5f * decay;
                }
            }
        }

        // 3. Promotion
        if (ap == 1 && ((piece > 0 && tr == 7) || (piece < 0 && tr == 0))) s += 8.0f * decay;

        // 4. King: move/castle
        if (ap == 6) {
            s -= 3.0f * decay;
            if (std::abs(tc - fc) == 2) s += 4.0f * decay;
        }

        // 5. Check bonus
        if (ekr >= 0 && gives_check_approx(board, tr, tc, ap, side, ekr, ekc)) s += 0.8f * decay;

        // 6. PST
        int pst_row = (side == 1) ? tr : (7 - tr);
        s += heuristic_tables::PST[ap][pst_row][tc] * decay;

        priors.emplace_back(m, with_piece_share(m, std::max(1e-9f, s)));
    }
    return priors;
}

float tactical_value(const ChessPosition& pos, int perspective) {
    int side = pos.current_player();
    auto legal = pos.legal_moves();

    if (legal.count == 0) {
        if (pos.in_check(side)) return (-side == perspective) ? 1.0f : -1.0f;
        return 0.0f;  // stalemate
    }

    if (exists_mate_in_one(pos)) return (side == perspective) ? 1.0f : -1.0f;

    auto board = pos.board();
    float v_white = material_white(board);

    if (pos.in_check(-side)) v_white += (side == 1) ? 0.15f : -0.15f;
    if (pos.in_check(side)) v_white -= (side == 1) ? 0.20f : -0.20f;

    int my_mob = legal.count;
    int opp_mob = mobility_score(pos.state(), -side);
    float mob = std::tanh(static_cast<float>(my_mob - opp_mob) / 30.0f);
    v_white += 0.10f * (side == 1 ? mob : -mob);

    float ks_w = king_safety_penalty(board, 1);
    float ks_b = king_safety_penalty(board, -1);
    v_white += ks_w - ks_b;

    v_white = std::clamp(v_white, -1.0f, 1.0f);
    return (perspective == 1) ? v_white : -v_white;
}

}  // namespace heuristic

void HeuristicEvaluator::expand(MCTSNode* node, const ChessPosition& pos) {
    auto pi = heuristic::heuristic_policy_push(pos, cycle_);

    float sum = 0.0f;
    for (auto& [mv, p] : pi) sum += p;

    node->capacity_untried = static_cast<int>(std::max<size_t>(1, pi.size()));
    node->untried = untried_pool::alloc(node->capacity_untried);
    node->num_untried = static_cast<int>(pi.size());
    for (size_t i = 0; i < pi.size(); i++) {
        node->untried[i].move = pi[i].first;
        // Normalized to sum 1, as the IEvaluator contract asks.
        node->untried[i].prior = (sum > 1e-9f) ? pi[i].second / sum : (1.0f / static_cast<float>(std::max<size_t>(1, pi.size())));
        node->untried[i].repeat_penalty = 0.0f;
    }
    node->expanded = true;
}

bool HeuristicEvaluator::expand_and_evaluate(MCTSNode* node, const ChessPosition& pos, int root_perspective, float* out_value) {
    expand(node, pos);
    *out_value = heuristic::tactical_value(pos, root_perspective);
    return true;
}

float HeuristicEvaluator::evaluate(const ChessPosition& pos, int root_perspective) {
    return heuristic::tactical_value(pos, root_perspective);
}

std::array<float, feature::FEATURE_SIZE> HeuristicEvaluator::extract_features(const ChessPosition& pos) {
    std::array<float, feature::FEATURE_SIZE> feats{};
    encoder::encode_current_only(pos.state(), &feats);
    return feats;
}

void HeuristicEvaluator::evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                                        const std::vector<int8_t>& /*leaf_stm*/,
                                        int /*root_perspective*/, std::vector<float>* out_values) {
    // Unreachable in practice: supports_batch() returns false for this
    // backend (see the note there), so choose_move never takes
    // run_sims_batched and no leaf is ever routed here; it only satisfies the
    // IEvaluator interface. supports_batch() must stay false unless a real
    // evaluation from the feature planes is written here: leaves that reach
    // cfg.max_depth arrive here without a value and would back up 0.0.
    out_values->assign(features.size(), 0.0f);
}
