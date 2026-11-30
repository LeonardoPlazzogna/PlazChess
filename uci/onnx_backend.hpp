#pragma once
#include <memory>
#include <string>
#include "inference_types.hpp"

// The network on ONNX Runtime instead of LibTorch: the same contract as
// LibTorchBackend (engine_cpp/include/libtorch_backend.hpp), so the rest of
// the engine (InferenceEngine, the search) is the same.
//
// The model: input "planes" [n, 105, 8, 8]; outputs p_from [n, 64], p_delta [n, 64, 64],
// wdl [n, 3] (logits: win, draw, loss), moves_left [n, 1], promo [n, 8, 3, 4].
// The scalar value is derived from the WDL as model.py does:
// P(win) - P(loss) - contempt * P(draw), with LR1's contempt of 0.
class OnnxBackend : public IModelBackend {
public:
    // threads: ONNX Runtime's intra-op threads, 0 for its own choice.
    OnnxBackend(const std::string& model_path, int threads);
    ~OnnxBackend() override;

    OnnxBackend(const OnnxBackend&) = delete;
    OnnxBackend& operator=(const OnnxBackend&) = delete;

    void forward(const float* features, int n, float* out_from_logits,
                 float* out_delta_logits, float* out_values) override;
    bool forward_with_promo(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                            float* out_values, float* out_promo_logits) override;

    // The raw WDL logits of the last forward pass, [n, 3]: for the checks.
    const float* last_wdl() const;

    // The moves-left head of the last forward pass, [n] (plies to the end).
    const float* last_moves_left() const override;


private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
