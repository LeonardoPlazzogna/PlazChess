#pragma once
#include <chrono>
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

private:
    std::chrono::microseconds simulated_latency_;
};
