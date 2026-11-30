#include "fake_backend.hpp"
#include <algorithm>
#include <cmath>
#include <thread>
#include "feature_config.hpp"

void FakeBackend::forward(const float* features, int n, float* out_from_logits,
                           float* out_delta_logits, float* out_values) {
    // Simulates the non-zero latency of a real GPU forward pass: important to
    // realistically exercise InferenceEngine's batch accumulation window
    // (without this sleep, every batch would almost always contain a single
    // request, given how fast the rest of the mock work is).
    if (simulated_latency_.count() > 0) std::this_thread::sleep_for(simulated_latency_);

    for (int b = 0; b < n; b++) {
        const float* f = features + static_cast<size_t>(b) * feature::FEATURE_SIZE;
        float material = 0.0f;
        for (int plane = 0; plane < 6; plane++)
            for (int sq = 0; sq < 64; sq++) material += f[plane * 64 + sq];
        for (int plane = 6; plane < 12; plane++)
            for (int sq = 0; sq < 64; sq++) material -= f[plane * 64 + sq];

        float* fl = out_from_logits + static_cast<size_t>(b) * 64;
        float* dl = out_delta_logits + static_cast<size_t>(b) * 64 * 64;
        for (int i = 0; i < 64; i++) fl[i] = 0.01f * static_cast<float>(i % 7);
        for (int i = 0; i < 64 * 64; i++) dl[i] = 0.01f * static_cast<float>(i % 11);

        out_values[b] = std::tanh(material / 10.0f);
    }
}

bool FakeBackend::forward_with_promo(const float* features, int n, float* out_from_logits,
                                     float* out_delta_logits, float* out_values, float* out_promo_logits) {
    forward(features, n, out_from_logits, out_delta_logits, out_values);
    if (promo_logits_.size() != static_cast<size_t>(PROMO_HEAD_SIZE)) return false;
    for (int b = 0; b < n; b++)
        std::copy(promo_logits_.begin(), promo_logits_.end(), out_promo_logits + static_cast<size_t>(b) * PROMO_HEAD_SIZE);
    return true;
}
