#pragma once
#include "evaluator.hpp"
#include "feature_config.hpp"

// Minimal evaluation backend (material + uniform priors). Serves ONLY to
// validate the MCTS algorithm's mechanics in isolation, without the
// LibTorch inference engine — in production InferenceEngineEvaluator
// replaces this class behind the same IEvaluator interface, without
// touching mcts_search. NOT the production backend.
class MaterialEvaluator : public IEvaluator {
public:
    void expand(MCTSNode* node, const ChessPosition& pos) override;
    bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos,
                              int root_perspective, float* out_value) override;
    float evaluate(const ChessPosition& pos, int root_perspective) override;
    bool supports_batch() const override { return true; }
    std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition& pos) override;
    void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                        const std::vector<int8_t>& leaf_stm,
                        int root_perspective, std::vector<float>* out_values) override;

private:
    float material_value_white_pov(const ChessPosition& pos) const;
};
