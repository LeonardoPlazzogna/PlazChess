// Parity of a network with the promotion head between PyTorch and the
// engine (tests/test_promo_head.py). For each FEN of a file, with
// --underpromotion on: the input planes the engine gives the network, the raw
// outputs LibTorch returns for them (from, delta, value, promotion head) and
// the prior the InferenceEngine gives every legal move. The test runs the
// same network in PyTorch on those inputs and compares both.
//
//   promo_parity MODEL_JIT FENS_FILE OUT_DIR [device]
//
// writes OUT_DIR/features.bin   [N, FEATURE_SIZE] float32
//        OUT_DIR/raw.bin        [N, 64 + 64*64 + 1 + PROMO_HEAD_SIZE] float32
//        OUT_DIR/priors.txt     "position uci prior" per legal move (a
//                               promotion's uci ends with its piece, q r b n)
//        OUT_DIR/head.txt       "yes" if the network has the promotion head
// Compiled only with WITH_LIBTORCH=ON.

#include "board.hpp"
#include "chess_position.hpp"
#include "encoder.hpp"
#include "engine_init.hpp"
#include "inference_engine.hpp"
#include "inference_evaluator.hpp"
#include "libtorch_backend.hpp"
#include "movegen.hpp"
#include "opening_book.hpp"
#include "untried_pool.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "feature_config.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: promo_parity MODEL_JIT FENS_FILE OUT_DIR [device]\n");
        return 2;
    }
    const std::string model = argv[1], fens_path = argv[2], out_dir = argv[3];
    const std::string device = argc > 4 ? argv[4] : "cpu";
    init_engine_tables();
    movegen::set_underpromotion(true);

    std::vector<std::string> fens;
    {
        std::ifstream f(fens_path);
        for (std::string line; std::getline(f, line);)
            if (!line.empty()) fens.push_back(line);
    }
    LibTorchBackend raw_backend(model, device, /*use_fp16=*/false);
    InferenceEngine engine(std::make_unique<LibTorchBackend>(model, device, /*use_fp16=*/false), /*max_batch=*/8,
                           /*flush_us=*/0);
    engine.start();

    std::ofstream features(out_dir + "/features.bin", std::ios::binary), raw(out_dir + "/raw.bin", std::ios::binary);
    std::ofstream priors(out_dir + "/priors.txt");
    bool head = true;
    {
        InferenceEngineEvaluator ev(engine, 8);
        for (size_t k = 0; k < fens.size(); k++) {
            ChessPosition pos;
            std::string err;
            if (!pos.set_fen(fens[k], &err)) {
                std::fprintf(stderr, "bad FEN %s: %s\n", fens[k].c_str(), err.c_str());
                return 1;
            }
            std::array<float, feature::FEATURE_SIZE> x{};
            encoder::encode_position_stm(pos, &x);  // as InferenceEngineEvaluator::fill_request
            std::vector<float> from(64), delta(64 * 64), value(1), promo(PROMO_HEAD_SIZE, 0.0f);
            head = raw_backend.forward_with_promo(x.data(), 1, from.data(), delta.data(), value.data(), promo.data()) &&
                   head;
            features.write(reinterpret_cast<const char*>(x.data()), sizeof(float) * x.size());
            for (const auto* v : {&from, &delta, &value, &promo})
                raw.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(sizeof(float) * v->size()));

            MCTSNode node{};
            float val = 0.0f;
            ev.expand_and_evaluate(&node, pos, /*root_perspective=*/1, &val);
            for (int i = 0; i < node.num_untried; i++) {
                const Move m = node.untried[i].move;
                std::string uci = opening_book::to_uci(m);
                if (std::abs(get_piece_at(pos.state(), m.fr * 8 + m.fc)) == 1 && (m.tr == 0 || m.tr == 7))
                    uci += "qrbn"[m.promo];
                char line[96];
                std::snprintf(line, sizeof line, "%zu %s %.9g\n", k, uci.c_str(), node.untried[i].prior);
                priors << line;
            }
            untried_pool::release(node.untried, node.capacity_untried);
        }
    }
    engine.stop();
    std::ofstream(out_dir + "/head.txt") << (head ? "yes" : "no") << "\n";
    std::printf("promo_parity: %zu positions, promotion head %s\n", fens.size(), head ? "yes" : "no");
    return 0;
}
