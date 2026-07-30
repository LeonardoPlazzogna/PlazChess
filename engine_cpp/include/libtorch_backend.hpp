#pragma once
#include <memory>
#include <string>
#include "inference_types.hpp"

// Production backend: loads the traced TorchScript model already exported
// by train.py (weights_path.replace(".pt", "_jit.pt"), see its jit.trace call)
// and runs it via LibTorch (PyTorch's C++ API).
//
// WARNING: compiled ONLY if the CMake option WITH_LIBTORCH is enabled.
// Written for PyTorch 2.9.1 / CUDA 13.0 (the training machine's specs as
// provided by the user) following LibTorch's documented API, stable across
// many versions — but NOT buildable without a LibTorch/CUDA installation.
// Must be validated on the training machine before production use, by
// comparing the output against the same model loaded via torch.jit.load in
// Python (~1e-4 tolerance in fp32, see tools/parity_check_libtorch.cpp).
class LibTorchBackend : public IModelBackend {
public:
    // jit_model_path: path to the *_jit.pt file.
    // device: "cuda" or "cpu" (same string accepted by torch.device in Python).
    // use_fp16: runs the forward pass in half precision on CUDA (same choice
    //   as the prototype's _inference_server_proc, use_half flag).
    LibTorchBackend(const std::string& jit_model_path, const std::string& device, bool use_fp16);
    ~LibTorchBackend() override;

    LibTorchBackend(const LibTorchBackend&) = delete;
    LibTorchBackend& operator=(const LibTorchBackend&) = delete;

    void forward(const float* features, int n, float* out_from_logits,
                 float* out_delta_logits, float* out_values) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
