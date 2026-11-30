// The ONNX Runtime backend against PyTorch: 16 inputs (uci/models/
// lr1-c1000.onnx.check.bin) and the outputs PyTorch gives for them
// (check_outputs.bin, written from .check.json by check_backend.py).
//   check_backend <model.onnx> <check.bin> <check_outputs.bin>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "feature_config.hpp"
#include "move.hpp"
#include "onnx_backend.hpp"

static std::vector<float> read_all(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<float> v(static_cast<size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: check_backend <model.onnx> <check.bin> <check_outputs.bin>\n");
        return 2;
    }
    const auto x = read_all(argv[2]);
    const auto ref = read_all(argv[3]);
    const int n = static_cast<int>(x.size() / feature::FEATURE_SIZE);
    OnnxBackend net(argv[1], 0);
    std::vector<float> from(n * 64), delta(n * 4096), value(n), promo(n * PROMO_HEAD_SIZE);
    net.forward_with_promo(x.data(), n, from.data(), delta.data(), value.data(), promo.data());
    // reference layout: p_from, p_delta, wdl, moves_left, promo
    size_t at = 0;
    auto worst = [&](const float* got, size_t count) {
        double w = 0;
        for (size_t i = 0; i < count; i++) w = std::fmax(w, std::fabs(got[i] - ref[at + i]));
        at += count;
        return w;
    };
    const double wf = worst(from.data(), from.size());
    const double wd = worst(delta.data(), delta.size());
    const double ww = worst(net.last_wdl(), static_cast<size_t>(n) * 3);
    at += n;  // moves_left: not used by the engine
    const double wp = worst(promo.data(), promo.size());
    std::printf("%d positions; largest difference from PyTorch: from %.2e, delta %.2e, wdl %.2e, promo %.2e\n", n,
                wf, wd, ww, wp);
    const bool ok = wf < 1e-3 && wd < 1e-3 && ww < 1e-3 && wp < 1e-3 && at == ref.size();
    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
