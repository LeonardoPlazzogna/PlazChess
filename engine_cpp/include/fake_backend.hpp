#pragma once
#include <chrono>
#include <vector>
#include "inference_types.hpp"

// Deterministic mock backend (no dependency on LibTorch), used to validate
// InferenceEngine's CONCURRENCY and BATCHING without a GPU/CUDA.
// Doesn't produce chess-sensible policy/value — only
// well-formed output (finite, deterministic for the same input) to exercise
// the whole request -> queue -> batch -> response path under real
// multi-thread load.
class FakeBackend : public IModelBackend {
public:
    explicit FakeBackend(std::chrono::microseconds simulated_latency = std::chrono::microseconds(200))
        : simulated_latency_(simulated_latency) {}

    void forward(const float* features, int n, float* out_from_logits,
                 float* out_delta_logits, float* out_values) override;

    // With set_promo_logits (PROMO_HEAD_SIZE values), a network with the
    // promotion head giving those logits for every position; without, a
    // network without the head.
    bool forward_with_promo(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                            float* out_values, float* out_promo_logits) override;
    void set_promo_logits(std::vector<float> logits) { promo_logits_ = std::move(logits); }

private:
    std::chrono::microseconds simulated_latency_;
    std::vector<float> promo_logits_;
};
