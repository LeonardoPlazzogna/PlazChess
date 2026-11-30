#pragma once
#include <memory>
#include <string>
#include "inference_types.hpp"

// Production backend: loads the traced TorchScript model already exported
// by train.py (weights_path.replace(".pt", "_jit.pt"), see its jit.trace call)
// and runs it via LibTorch (PyTorch's C++ API).
//
// Compiled ONLY if the CMake option WITH_LIBTORCH is enabled, against
// PyTorch 2.9.1 / CUDA 13.0. tools/parity_check_libtorch.cpp compares its
// output with the same model loaded via torch.jit.load in Python (~1e-4
// tolerance in fp32).
class LibTorchBackend : public IModelBackend {
public:
    // jit_model_path: path to the *_jit.pt file.
    // device: "cuda" or "cpu" (same string accepted by torch.device in Python).
    // use_fp16: runs the forward pass in half precision on CUDA.
    LibTorchBackend(const std::string& jit_model_path, const std::string& device, bool use_fp16);
    ~LibTorchBackend() override;

    LibTorchBackend(const LibTorchBackend&) = delete;
    LibTorchBackend& operator=(const LibTorchBackend&) = delete;

    void forward(const float* features, int n, float* out_from_logits,
                 float* out_delta_logits, float* out_values) override;
    // The promotion head is the 4th output of a network that has one; a
    // network without it has 3.
    bool forward_with_promo(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                            float* out_values, float* out_promo_logits) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
