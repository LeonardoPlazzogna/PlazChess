#include "policy_targets.hpp"
#include "canonical.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace policy_targets {

float tau_schedule_explore(int ply) {
    static const std::vector<std::pair<int, float>> points = {
        {1, 2.0f}, {10, 1.5f}, {20, 1.0f}, {30, 0.75f}, {40, 0.5f}};

    if (ply <= points.front().first) return points.front().second;
    if (ply >= points.back().first) return points.back().second;

    for (size_t i = 0; i + 1 < points.size(); i++) {
        int p0 = points[i].first;
        float t0 = points[i].second;
        int p1 = points[i + 1].first;
        float t1 = points[i + 1].second;
        if (ply >= p0 && ply <= p1) {
            float frac = static_cast<float>(ply - p0) / static_cast<float>(p1 - p0);
            return t0 + frac * (t1 - t0);
        }
    }
    return points.back().second;
}

float explore_temperature(int ply, int temp_zero_after_ply) {
    if (temp_zero_after_ply > 0 && ply > temp_zero_after_ply) return 0.0f;
    return tau_schedule_explore(ply);
}

float get_draw_penalty(int cycle) { return cycle <= 10 ? 0.12f : 0.05f; }

Move sample_policy_move(const std::vector<std::pair<Move, float>>& pi, float tau, float eps, std::mt19937& rng) {
    size_t n = pi.size();
    std::vector<double> probs(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = std::max(static_cast<double>(pi[i].second), 1e-12);
        probs[i] = (tau > 0.0f) ? std::pow(v, 1.0 / tau) : v;
        sum += probs[i];
    }
    for (size_t i = 0; i < n; i++) probs[i] /= (sum + 1e-12);

    if (eps > 0.0f) {
        double uniform = 1.0 / static_cast<double>(n);
        double s = 0.0;
        for (size_t i = 0; i < n; i++) {
            probs[i] = (1.0 - eps) * probs[i] + eps * uniform;
            s += probs[i];
        }
        for (size_t i = 0; i < n; i++) probs[i] /= (s + 1e-12);
    }

    bool deterministic = (tau <= 0.0f && eps == 0.0f);
    if (deterministic) {
        size_t best = 0;
        for (size_t i = 1; i < n; i++)
            if (probs[i] > probs[best]) best = i;
        return pi[best].first;
    }

    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += probs[i];
        if (r <= acc) return pi[i].first;
    }
    return pi.back().first;
}

void build_pf_pd(const std::vector<std::pair<Move, float>>& pi, float* pf_out, float* pd_out, bool flip) {
    std::fill(pf_out, pf_out + 64, 0.0f);
    std::fill(pd_out, pd_out + 64 * 64, 0.0f);

    for (const auto& [mv, p] : pi) {
        int f = mv.fr * 8 + mv.fc;
        int t = mv.tr * 8 + mv.tc;
        if (flip) {  // Black to move: bin in the canonical frame
            f = canonical::flip_square(f);
            t = canonical::flip_square(t);
        }
        pf_out[f] += p;
        pd_out[static_cast<size_t>(f) * 64 + t] += p;
    }

    for (int f = 0; f < 64; f++) {
        float row_sum = pf_out[f];
        if (row_sum > 1e-12f) {
            for (int t = 0; t < 64; t++) pd_out[static_cast<size_t>(f) * 64 + t] /= row_sum;
        }
    }
}

void build_pp(const std::vector<std::pair<Move, float>>& pi, const BoardState& st, float* pp_out) {
    std::fill(pp_out, pp_out + PROMO_HEAD_SIZE, 0.0f);

    for (const auto& [mv, p] : pi) {
        if (std::abs(get_piece_at(st, mv.fr * 8 + mv.fc)) != 1 || (mv.tr != 0 && mv.tr != 7)) continue;
        const int row = mv.fc * 3 + (mv.tc - mv.fc + 1);
        pp_out[row * 4 + mv.promo] += p;
    }

    for (int row = 0; row < PROMO_HEAD_SIZE / 4; row++) {
        float* r = pp_out + row * 4;
        const float sum = r[0] + r[1] + r[2] + r[3];
        if (sum > 1e-12f)
            for (int k = 0; k < 4; k++) r[k] /= sum;
    }
}

void apply_label_smoothing(std::vector<std::pair<Move, float>>* pi, float policy_smooth_eps) {
    if (policy_smooth_eps <= 0.0f || pi->empty()) return;

    float k = static_cast<float>(pi->size());
    float eps_local = policy_smooth_eps * std::min(1.0f, k / 40.0f);
    if (eps_local <= 0.0f) return;

    float uniform = 1.0f / k;
    float sum = 0.0f;
    for (auto& [mv, p] : *pi) {
        p = (1.0f - eps_local) * p + eps_local * uniform;
        sum += p;
    }
    if (sum > 1e-12f)
        for (auto& [mv, p] : *pi) p /= sum;
}

std::vector<float> compute_z_labels(int winner, const std::vector<int8_t>& players, float draw_penalty) {
    std::vector<float> z(players.size());
    for (size_t i = 0; i < players.size(); i++) {
        if (winner != 0) {
            z[i] = (players[i] == winner) ? 1.0f : -1.0f;
        } else {
            z[i] = -std::fabs(draw_penalty);
        }
    }
    return z;
}

}  // namespace policy_targets
