#pragma once
#include <array>
#include <vector>
#include "mcts_types.hpp"
#include "chess_position.hpp"
#include "feature_config.hpp"

// Interface that decouples the MCTS algorithm (mcts_search) from the
// evaluation backend.
//
// Implementations:
//  - MaterialEvaluator (evaluator_material.hpp): material evaluation,
//    uniform priors — serves ONLY to validate the algorithm's mechanics
//    (PUCT, progressive widening, TT, Dirichlet, virtual loss), not the
//    production backend.
//  - InferenceEngineEvaluator (inference_evaluator.hpp): bridges to the
//    LibTorch inference thread via the lock-free queue.
class IEvaluator {
public:
    virtual ~IEvaluator() = default;

    // Expands node->untried with the legal moves weighted by prior
    // (equivalent to expand_node_via_python / policy_arrays). Must set
    // node->expanded = true.
    virtual void expand(MCTSNode* node, const ChessPosition& pos) = 0;

    // Expands AND evaluates in a single call. Returns true if the value was
    // obtained — in that case the caller must NOT call evaluate() separately.
    virtual bool expand_and_evaluate(MCTSNode* node, const ChessPosition& pos,
                                      int root_perspective, float* out_value) = 0;

    // Single evaluation of an already-expanded leaf (evaluate_leaf_via_python).
    virtual float evaluate(const ChessPosition& pos, int root_perspective) = 0;

    // If true, choose_move uses run_sims_batched (waves of leaves + batched
    // evaluation); if false, it uses simulate_once_pushpop (one evaluation
    // per simulation).
    virtual bool supports_batch() const = 0;

    virtual std::array<float, feature::FEATURE_SIZE> extract_features(const ChessPosition& pos) = 0;

    // leaf_stm[i] = side to move (+1 White / -1 Black) of the position
    // features[i] was extracted from. Needed by the NN backend, whose raw
    // value is relative to the side to move, to convert it correctly to
    // root_perspective (see the value convention in inference_engine.cpp).
    // The material/heuristic evaluators ignore it: their raw value is
    // already relative to White and gets converted with sign(root_perspective).
    virtual void evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                                const std::vector<int8_t>& leaf_stm,
                                int root_perspective, std::vector<float>* out_values) = 0;
};
