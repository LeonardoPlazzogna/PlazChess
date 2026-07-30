// Compiled only if WITH_LIBTORCH is enabled (see CMakeLists.txt) — requires
// the LibTorch headers. Written and reviewed carefully following the
// documented API, but must be VALIDATED on a machine with LibTorch/CUDA
// installed (see libtorch_backend.hpp).
#include "libtorch_backend.hpp"
#include "feature_config.hpp"
#include <torch/script.h>
#include <torch/torch.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

struct LibTorchBackend::Impl {
    torch::jit::script::Module module;
    torch::Device device;
    torch::ScalarType dtype;

    Impl(const std::string& path, const std::string& device_str, bool fp16)
        : device(device_str), dtype(fp16 ? torch::kFloat16 : torch::kFloat32) {
        // NOTE: torch::jit::load(path, device) — passing the device directly
        // to load — can fail with a cryptic "CUDA error: unknown error"
        // during deserialization (a known LibTorch bug/edge-case when the
        // move to GPU happens inside unpickling). So it's always loaded on
        // CPU first, then explicitly moved to the target device in a
        // separate step.
        module = torch::jit::load(path);
        module.to(device);
        // Also converts the WEIGHTS to fp16 (not just the input tensor in
        // forward()) — otherwise an fp16 input would still be multiplied
        // against fp32 weights, which isn't true fp16 inference (same choice
        // as the prototype: net.half() converts the whole module, not just
        // the input).
        module.to(dtype);
        module.eval();

        // Inference optimization:
        //   freeze()                -> inlines the weights as constants and
        //                              FUSES BatchNorm into the convs (BN-heavy
        //                              network: 20+ BN layers eliminated).
        //   optimize_for_inference()-> graph fusions/cleanup for inference.
        // Run AFTER .to(device)/.to(dtype)/.eval() so the optimization is for
        // the actual runtime config (fp16 on GPU). The two passes return a
        // new Module (they don't modify in-place).
        //
        // Defensive try/catch: if a pass doesn't support some graph
        // operation, it falls back to the NON-optimized module (identical
        // behavior to before) instead of making startup fail — this avoids
        // turning an optimization into a hard startup failure on the
        // training machine.
        //
        // TO VALIDATE on the training machine with the parity check
        // (tools/parity_check_libtorch): the conv-BN fusion can shift values
        // slightly, expected to be within fp16 tolerance.
        //
        // Guarded by WITH_INFER_OPT (defined by CMake, ON by default): with
        // -DWITH_INFER_OPT=OFF it compiles WITHOUT optimization, for the
        // before/after NPS comparison (see run_validation.sh).
#ifdef WITH_INFER_OPT
        try {
            module = torch::jit::freeze(module);
            module = torch::jit::optimize_for_inference(module);
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[LibTorchBackend] freeze/optimize_for_inference not applied (%s); "
                         "using the non-optimized module.\n", e.what());
        }
#endif
    }
};

LibTorchBackend::LibTorchBackend(const std::string& jit_model_path, const std::string& device, bool use_fp16)
    : impl_(std::make_unique<Impl>(jit_model_path, device, use_fp16)) {}

LibTorchBackend::~LibTorchBackend() = default;

void LibTorchBackend::forward(const float* features, int n, float* out_from_logits,
                               float* out_delta_logits, float* out_values) {
    torch::NoGradGuard no_grad;

    // features is [n, feature::INPUT_PLANES, 8, 8] contiguous float32, so the
    // traced model must have been built with the same in_planes. clone() because
    // torch::from_blob doesn't own the memory — the caller's buffer is a
    // vector local to InferenceEngine::run_loop's loop, it must not stay
    // alive beyond this call.
    auto options_cpu = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor x_cpu = torch::from_blob(const_cast<float*>(features), {n, feature::INPUT_PLANES, 8, 8}, options_cpu).clone();
    torch::Tensor x = x_cpu.to(impl_->device, impl_->dtype);

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(x);

    auto output = impl_->module.forward(inputs);
    auto tup = output.toTuple();

    // Same contract as model.py::PolicyValueNetFactored.forward():
    // (from_logits [B,64], delta_logits [B,64,64], value [B,1]).
    torch::Tensor from_logits = tup->elements()[0].toTensor().to(torch::kFloat32).to(torch::kCPU).contiguous();
    torch::Tensor delta_logits = tup->elements()[1].toTensor().to(torch::kFloat32).to(torch::kCPU).contiguous();
    torch::Tensor value = tup->elements()[2].toTensor().to(torch::kFloat32).to(torch::kCPU).contiguous();

    std::memcpy(out_from_logits, from_logits.data_ptr<float>(), static_cast<size_t>(n) * 64 * sizeof(float));
    std::memcpy(out_delta_logits, delta_logits.data_ptr<float>(), static_cast<size_t>(n) * 64 * 64 * sizeof(float));

    const float* vptr = value.data_ptr<float>();  // [n,1] -> flattened to [n]
    for (int i = 0; i < n; i++) out_values[i] = vptr[i];
}
