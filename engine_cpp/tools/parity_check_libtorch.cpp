// Numerical comparison of LibTorch (this executable) vs PyTorch (Python) on
// the exact same traced model and fixed input — see gen_parity_check_model.py,
// which generates test_input.bin/test_model_jit.pt and prints the reference
// values from Python to compare by hand against this program's output
// (expected tolerance ~1e-4/1e-5 in fp32 on CPU).
//
// Compiled ONLY with WITH_LIBTORCH=ON (requires libtorch_backend).

#include "libtorch_backend.hpp"
#include <cstdio>
#include <fstream>
#include <vector>
#include "feature_config.hpp"

int main(int argc, char** argv) {
    std::string model_path = (argc > 1) ? argv[1] : "test_model_jit.pt";
    std::string input_path = (argc > 2) ? argv[2] : "test_input.bin";
    std::string device = (argc > 3) ? argv[3] : "cpu";

    std::vector<float> x(feature::FEATURE_SIZE);
    std::ifstream f(input_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open %s (run gen_parity_check_model.py first)\n", input_path.c_str());
        return 1;
    }
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));

    LibTorchBackend backend(model_path, device, /*use_fp16=*/false);

    std::vector<float> from_logits(64), delta_logits(64 * 64), value(1);
    backend.forward(x.data(), 1, from_logits.data(), delta_logits.data(), value.data());

    std::printf("=== C++/LibTorch output (compare with the Python reference) ===\n");
    std::printf("from_logits[0:5]      = %f %f %f %f %f\n", from_logits[0], from_logits[1], from_logits[2],
                from_logits[3], from_logits[4]);
    std::printf("delta_logits[0,0:5]   = %f %f %f %f %f\n", delta_logits[0], delta_logits[1], delta_logits[2],
                delta_logits[3], delta_logits[4]);
    std::printf("value                 = %f\n", value[0]);
    std::printf("=====================================================================\n");
    return 0;
}
