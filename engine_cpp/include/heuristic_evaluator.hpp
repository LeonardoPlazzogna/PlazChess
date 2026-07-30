#pragma once
#include "evaluator.hpp"
#include "feature_config.hpp"

// Port of the Python prototype's heuristic_policy_push/tactical_value —
// backend used ONLY in cycle 1 of 1000 (HEURISTIC_CYCLES=1), before the
// neural network is trained. In later cycles InferenceEngineEvaluator is
// always used.
//
// The "decay" (0.85^(cycle-1)) scales the importance of all tactical bonuses
// relative to each move's base score of 1.0; below 0.01 (~cycle 30) the
// bonuses become negligible and the policy becomes effectively uniform.
class HeuristicEvaluator : public IEvaluator {
public:
    explicit HeuristicEvaluator(int cycle) : cycle_(cycle) {}

    void expand(MCTSNode* node, const ChessPosition& pos) override;
    bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos,
                              int root_perspective, float* out_value) override;
    float evaluate(const ChessPosition& pos, int root_perspective) override;
    // FALSE on purpose: batching exists to group leaves into a single GPU
    // forward pass through InferenceEngine, and this backend is pure CPU,
    // per-thread, with no queue — there is nothing to group. With true,
    // choose_move would take run_sims_batched, where leaves that reach
    // cfg.max_depth arrive at evaluate_many WITHOUT having gone through
    // expand_and_evaluate and would get a neutral 0.0 instead of their real
    // tactical_value. On the non-batched path evaluate() is called on the
    // actual leaf position, so the value is exact — and it is also cheaper,
    // since it skips the per-leaf extract_features (FEATURE_SIZE floats
    // built and copied for a backend that never looks at them).
    bool supports_batch() const override { return false; }
    std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition& pos) override;
    void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                        const std::vector<int8_t>& leaf_stm,
                        int root_perspective, std::vector<float>* out_values) override;

private:
    int cycle_;
};

namespace heuristic {

// Exposed separately to be testable/reusable independently of the
// IEvaluator interface.
std::vector<std::pair<Move, float>> heuristic_policy_push(const ChessPosition& pos, int cycle);
float tactical_value(const ChessPosition& pos, int perspective);

}  // namespace heuristic
