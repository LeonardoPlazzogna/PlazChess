#include "onnx_backend.hpp"

#ifdef _WIN32
// Windows: onnxruntime.dll is loaded with the network, not when the program
// starts (the build does not link onnxruntime.lib). ONNX Runtime needs
// Microsoft's Visual C++ runtime, which not every Windows has: without it the
// engine still answers "uci" and says what is missing, instead of a program
// that does not start at all.
#define ORT_API_MANUAL_INIT
#define NOMINMAX
#include <windows.h>
#endif
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "feature_config.hpp"
#include "move.hpp"

namespace {

#ifdef _WIN32
std::wstring widen(const std::string& s) {
    // model paths are ASCII or UTF-8; good enough for the engine's own folder
    std::wstring w;
    w.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0F; len = 3; }
        else { cp = c & 0x07; len = 4; }
        for (int k = 1; k < len && i + k < s.size(); k++) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        i += len;
        if (cp >= 0x10000) {
            cp -= 0x10000;
            w.push_back(static_cast<wchar_t>(0xD800 + (cp >> 10)));
            w.push_back(static_cast<wchar_t>(0xDC00 + (cp & 0x3FF)));
        } else {
            w.push_back(static_cast<wchar_t>(cp));
        }
    }
    return w;
}

// onnxruntime.dll from the program's folder, and the C++ API pointed at it;
// on failure, the reason in words a player can act on (thrown each time).
void load_runtime() {
    static std::once_flag once;
    static std::string failure;
    std::call_once(once, [] {
        std::vector<wchar_t> exe(32768);  // long paths too, beyond MAX_PATH
        const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
        std::wstring dir(exe.data(), n);
        dir = dir.substr(0, dir.find_last_of(L"\\/") + 1);
        const std::wstring dll = dir + L"onnxruntime.dll";
        // its own libraries are looked for next to it first, then in Windows
        HMODULE h = LoadLibraryExW(dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (h == nullptr) {
            const DWORD err = GetLastError();
            if (GetFileAttributesW(dll.c_str()) == INVALID_FILE_ATTRIBUTES)
                failure = "onnxruntime.dll is not next to the program: keep the package's files together";
            else if (err == ERROR_MOD_NOT_FOUND)  // 126: one of its own libraries is missing
                failure = "onnxruntime.dll needs Microsoft's Visual C++ Redistributable for x64, which this "
                          "computer lacks: https://aka.ms/vs/17/release/vc_redist.x64.exe";
            else
                failure = "onnxruntime.dll cannot start (Windows error " + std::to_string(err) +
                          "): download the package again";
            return;
        }
        using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();
        const auto get = reinterpret_cast<GetApiBase>(reinterpret_cast<void*>(GetProcAddress(h, "OrtGetApiBase")));
        const OrtApi* api = get != nullptr ? get()->GetApi(ORT_API_VERSION) : nullptr;
        if (api == nullptr) {
            failure = "onnxruntime.dll is not the version this program was built with (API " +
                      std::to_string(ORT_API_VERSION) + ")";
            return;
        }
        Ort::InitApi(api);
    });
    if (!failure.empty()) throw std::runtime_error(failure);
}
#else
void load_runtime() {}  // linked as usual: libonnxruntime needs only the system's libraries
#endif

}  // namespace

struct OnnxBackend::Impl {
    // errors only: a chess program has nowhere to show the rest
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "plazchess"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> wdl;
    std::vector<float> moves_left;

    Impl(const std::string& path, int threads) {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (threads > 0) opts.SetIntraOpNumThreads(threads);
        opts.SetInterOpNumThreads(1);
#ifdef _WIN32
        session = Ort::Session(env, widen(path).c_str(), opts);
#else
        session = Ort::Session(env, path.c_str(), opts);
#endif
    }
};

// ONNX Runtime is loaded before Impl's members, which already call it
OnnxBackend::OnnxBackend(const std::string& model_path, int threads)
    : impl_((load_runtime(), std::make_unique<Impl>(model_path, threads))) {}

OnnxBackend::~OnnxBackend() = default;

const float* OnnxBackend::last_wdl() const { return impl_->wdl.data(); }

const float* OnnxBackend::last_moves_left() const { return impl_->moves_left.data(); }


void OnnxBackend::forward(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                          float* out_values) {
    forward_with_promo(features, n, out_from_logits, out_delta_logits, out_values, nullptr);
}

bool OnnxBackend::forward_with_promo(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                                     float* out_values, float* out_promo_logits) {
    const int64_t shape[4] = {n, feature::INPUT_PLANES, 8, 8};
    Ort::Value input = Ort::Value::CreateTensor<float>(impl_->cpu, const_cast<float*>(features),
                                                       static_cast<size_t>(n) * feature::FEATURE_SIZE, shape, 4);
    static const char* in_names[] = {"planes"};
    static const char* out_names[] = {"p_from", "p_delta", "wdl", "promo", "moves_left"};
    auto out = impl_->session.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 5);
    // the moves-left head ([n, 1], plies to the end), for the search's
    // moves-left option (SearchConfig::moves_left_slope)
    const float* ml = out[4].GetTensorData<float>();
    impl_->moves_left.assign(ml, ml + n);

    std::memcpy(out_from_logits, out[0].GetTensorData<float>(), sizeof(float) * n * 64);
    std::memcpy(out_delta_logits, out[1].GetTensorData<float>(), sizeof(float) * n * 64 * 64);
    const float* wdl = out[2].GetTensorData<float>();
    impl_->wdl.assign(wdl, wdl + static_cast<size_t>(n) * 3);
    for (int i = 0; i < n; i++) {
        // model.py: softmax over (win, draw, loss), value = P(win) - P(loss)
        const float w = wdl[i * 3], d = wdl[i * 3 + 1], l = wdl[i * 3 + 2];
        const float m = std::max(w, std::max(d, l));
        const float ew = std::exp(w - m), ed = std::exp(d - m), el = std::exp(l - m);
        out_values[i] = (ew - el) / (ew + ed + el);
    }
    if (out_promo_logits == nullptr) return false;
    std::memcpy(out_promo_logits, out[3].GetTensorData<float>(), sizeof(float) * n * PROMO_HEAD_SIZE);
    return true;
}
