#pragma once
#include "evaluator.hpp"
#include "inference_engine.hpp"
#include <vector>
#include <memory>
#include "feature_config.hpp"

// IEvaluator implementation that bridges to InferenceEngine — replaces
// MaterialEvaluator (tests only) as the production backend, without
// mcts_search having to change a single line: this is exactly the purpose
// the IEvaluator interface was introduced for.
//
// ONE INSTANCE PER self-play THREAD (like MctsTree/ChessPosition) — no
// concurrency in here, the only shared point is InferenceEngine itself.
class InferenceEngineEvaluator : public IEvaluator {
public:
    // max_batch_wave: must be >= the local wave size used by
    // mcts_search::choose_move (SearchConfig::leaf_batch_size, 32 by default)
    // — sizes the request pool used ONLY by evaluate_many, separate from the
    // single request reused by expand/expand_and_evaluate/evaluate (always
    // synchronous, one at a time, no risk of overwriting a request still
    // "in flight").
    explicit InferenceEngineEvaluator(InferenceEngine& engine, int max_batch_wave = 8);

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
    void fill_request(InferenceRequest& req, const ChessPosition& pos, int root_perspective);
    void fill_node_from_request(MCTSNode* node, const InferenceRequest& req);

    InferenceEngine& engine_;
    InferenceRequest single_req_;  // expand / expand_and_evaluate / evaluate
    std::vector<std::unique_ptr<InferenceRequest>> batch_pool_;  // evaluate_many only
};
