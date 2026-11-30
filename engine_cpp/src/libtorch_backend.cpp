// Compiled only if WITH_LIBTORCH is enabled (see CMakeLists.txt) — requires
// the LibTorch headers. Written and reviewed carefully following the
// documented API, but must be VALIDATED on a machine with LibTorch/CUDA
// installed (see libtorch_backend.hpp).
#include "libtorch_backend.hpp"
#include "feature_config.hpp"
#include <torch/script.h>
#include <torch/torch.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

struct LibTorchBackend::Impl {
    torch::jit::script::Module module;
    torch::Device device;
    torch::ScalarType dtype;
    // NHWC layout for the conv weights and the input batch (see below).
    bool channels_last = false;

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
        // against fp32 weights, which isn't true fp16 inference.
        module.to(dtype);
        module.eval();

        // CHANNELS-LAST on CUDA: the conv weights are stored NHWC here, before
        // freeze() bakes them into the graph, and forward() hands the input
        // over in the same layout. The tensor cores' convolution kernels are
        // NHWC-native, so this skips the layout conversions cuDNN otherwise
        // performs around every conv. Same operations, only the summation
        // order inside the kernels changes, i.e. fp16 rounding-level
        // differences. PLAZ_CHANNELS_LAST=0 turns it off.
        const char* cl_env = std::getenv("PLAZ_CHANNELS_LAST");
        channels_last = device.is_cuda() && !(cl_env && std::string(cl_env) == "0");
        if (channels_last) {
            torch::NoGradGuard no_grad;
            for (auto p : module.parameters())
                if (p.dim() == 4) p.set_data(p.contiguous(at::MemoryFormat::ChannelsLast));
        }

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
        // operation, it falls back to the NON-optimized module instead of
        // making startup fail. The conv-BN fusion can shift values slightly,
        // within fp16 tolerance (tools/parity_check_libtorch).
        //
        // Guarded by WITH_INFER_OPT (defined by CMake, ON by default):
        // -DWITH_INFER_OPT=OFF compiles WITHOUT optimization, for the NPS
        // comparison of run_validation.sh.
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
    forward_with_promo(features, n, out_from_logits, out_delta_logits, out_values, nullptr);
}

bool LibTorchBackend::forward_with_promo(const float* features, int n, float* out_from_logits,
                                         float* out_delta_logits, float* out_values, float* out_promo_logits) {
    torch::NoGradGuard no_grad;

    // features is [n, feature::INPUT_PLANES, 8, 8] contiguous float32, so the
    // traced model must have been built with the same in_planes. from_blob
    // doesn't own the memory, which is fine: the caller's buffer stays alive
    // for the whole call, and the blocking .to() has finished reading it
    // before returning.
    auto options_cpu = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor x_cpu = torch::from_blob(const_cast<float*>(features), {n, feature::INPUT_PLANES, 8, 8}, options_cpu);
    torch::Tensor x = x_cpu.to(impl_->device, impl_->dtype);
    if (impl_->channels_last) x = x.contiguous(at::MemoryFormat::ChannelsLast);  // see Impl

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(x);

    auto output = impl_->module.forward(inputs);
    auto tup = output.toTuple();

    // Same contract as model.py::PolicyValueNetFactored.forward():
    // (from_logits [B,64], delta_logits [B,64,64], value [B,1]). Each output
    // is copied straight into the caller's float32 buffer: copy_ converts the
    // dtype and moves it to the CPU in one blocking step.
    torch::from_blob(out_from_logits, {n, 64}, options_cpu).copy_(tup->elements()[0].toTensor());
    torch::from_blob(out_delta_logits, {n, 64, 64}, options_cpu).copy_(tup->elements()[1].toTensor());
    torch::from_blob(out_values, {n}, options_cpu).copy_(tup->elements()[2].toTensor().reshape({n}));
    // (..., promo_logits [B,8,3,4]) for a network with the promotion head.
    if (tup->elements().size() < 4 || out_promo_logits == nullptr) return false;
    torch::from_blob(out_promo_logits, {n, PROMO_HEAD_SIZE}, options_cpu)
        .copy_(tup->elements()[3].toTensor().reshape({n, PROMO_HEAD_SIZE}));
    return true;
}
