#include "inference_evaluator.hpp"
#include "board.hpp"
#include "encoder.hpp"
#include "movegen.hpp"
#include "untried_pool.hpp"
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include "feature_config.hpp"

InferenceEngineEvaluator::InferenceEngineEvaluator(InferenceEngine& engine, int max_batch_wave)
    : engine_(engine) {
    batch_pool_.reserve(max_batch_wave);
    for (int i = 0; i < max_batch_wave; i++) batch_pool_.push_back(std::make_unique<InferenceRequest>());
}

void InferenceEngineEvaluator::fill_request(InferenceRequest& req, const ChessPosition& pos, int root_perspective) {
    // Canonicalized features (from the perspective of the side to move); the
    // legal moves stay in ABSOLUTE coordinates, the policy gather converts
    // them to the canonical frame using req.canonical_flip (see
    // postprocess_and_write).
    encoder::encode_position_stm(pos, reinterpret_cast<std::array<float, feature::FEATURE_SIZE>*>(req.features));
    auto legal = pos.legal_moves();
    req.n_legal = static_cast<uint16_t>(legal.count);
    std::memcpy(req.legal_from_to, legal.moves, static_cast<size_t>(legal.count) * sizeof(uint16_t));
    req.perspective = static_cast<int8_t>(root_perspective);
    req.canonical_flip = (pos.state().side_to_move == 1);  // true if Black is to move
    // With --underpromotion, which moves are promotions (a pawn to the last
    // rank): their piece's probability comes from the promotion head.
    std::memset(req.promotion_bits, 0, sizeof(req.promotion_bits));
    if (movegen::underpromotion())
        for (int k = 0; k < legal.count; k++) {
            const int sq = squares_of(legal.moves[k]), from = sq / 64, to_rank = (sq % 64) / 8;
            if ((to_rank == 0 || to_rank == 7) && std::abs(get_piece_at(pos.state(), from)) == 1)
                req.promotion_bits[k >> 6] |= uint64_t{1} << (k & 63);
        }
}

void InferenceEngineEvaluator::fill_node_from_request(MCTSNode* node, const InferenceRequest& req) {
    node->capacity_untried = std::max(1, static_cast<int>(req.n_legal));
    node->untried = untried_pool::alloc(node->capacity_untried);
    node->num_untried = req.n_legal;
    for (int i = 0; i < req.n_legal; i++) {
        node->untried[i].move = index_to_move(req.legal_from_to[i]);
        node->untried[i].prior = req.out_probs[i];
        node->untried[i].repeat_penalty = 0.0f;
    }
    node->m_net = req.out_moves_left;  // UCI engine: -1 without the moves-left head
    node->expanded = true;
}

void InferenceEngineEvaluator::expand(MCTSNode* node, const ChessPosition& pos) {
    // Perspective doesn't affect the policy (softmax masked over legal moves,
    // independent of the sign used to interpret the value) — +1 is a neutral
    // convention, only out_probs matters here.
    fill_request(single_req_, pos, /*root_perspective=*/1);
    engine_.submit_and_wait(&single_req_);
    fill_node_from_request(node, single_req_);
}

bool InferenceEngineEvaluator::expand_and_evaluate(MCTSNode* node, const ChessPosition& pos,
                                                    int root_perspective, float* out_value) {
    fill_request(single_req_, pos, root_perspective);
    engine_.submit_and_wait(&single_req_);
    fill_node_from_request(node, single_req_);
    *out_value = single_req_.out_value;
    return true;
}

float InferenceEngineEvaluator::evaluate(const ChessPosition& pos, int root_perspective) {
    // Canonicalized features for the value-only request too (the network is
    // always evaluated on canonical input). The value does NOT depend on
    // canonical_flip (its interpretation uses only perspective).
    encoder::encode_position_stm(pos, reinterpret_cast<std::array<float, feature::FEATURE_SIZE>*>(single_req_.features));
    single_req_.n_legal = 0;  // value only
    single_req_.perspective = static_cast<int8_t>(root_perspective);
    single_req_.canonical_flip = (pos.state().side_to_move == 1);
    engine_.submit_and_wait(&single_req_);
    return single_req_.out_value;
}

std::array<float, feature::FEATURE_SIZE> InferenceEngineEvaluator::extract_features(const ChessPosition& pos) {
    // Canonicalized features: used for the batched value-only path
    // (run_sims_batched -> evaluate_many). Here too the value doesn't depend
    // on the moves' frame, so canonical_flip doesn't need to be propagated.
    std::array<float, feature::FEATURE_SIZE> feats{};
    encoder::encode_position_stm(pos, &feats);
    return feats;
}

void InferenceEngineEvaluator::evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                                              const std::vector<int8_t>& leaf_stm,
                                              int root_perspective, std::vector<float>* out_values) {
    size_t n = features.size();
    out_values->resize(n);
    if (n == 0) return;

    if (n > batch_pool_.size()) {
        // Shouldn't happen if max_batch_wave was sized correctly at
        // construction time (see comment in inference_evaluator.hpp) — still
        // degrades safely by processing in multiple rounds instead of
        // corrupting in-flight requests.
        std::vector<float> part;
        size_t done = 0;
        while (done < n) {
            size_t chunk = std::min(n - done, batch_pool_.size());
            std::vector<std::array<float, feature::FEATURE_SIZE>> sub(features.begin() + done, features.begin() + done + chunk);
            std::vector<int8_t> sub_stm(leaf_stm.begin() + done, leaf_stm.begin() + done + chunk);
            evaluate_many(sub, sub_stm, root_perspective, &part);
            std::copy(part.begin(), part.end(), out_values->begin() + done);
            done += chunk;
        }
        return;
    }

    // Submits all requests BEFORE waiting: this way InferenceEngine can group
    // them (together with those from other worker threads) into the same
    // batching window — this is what gives the batching benefit, compared to
    // sequential one-at-a-time calls.
    std::vector<InferenceRequest*> reqs(n);
    for (size_t i = 0; i < n; i++) {
        InferenceRequest& r = *batch_pool_[i];
        std::memcpy(r.features, features[i].data(), sizeof(r.features));
        r.n_legal = 0;
        r.perspective = static_cast<int8_t>(root_perspective);
        // canonical_flip = Black to move: here it's only needed for
        // interpreting the value (relative to the side to move ->
        // root_perspective), not for the policy (n_legal==0). The features
        // are already canonicalized by extract_features.
        r.canonical_flip = (leaf_stm[i] == -1);
        reqs[i] = &r;
        engine_.submit_async(&r);
    }
    for (size_t i = 0; i < n; i++) engine_.wait(reqs[i]);  // condition_variable wait with stall detection
    for (size_t i = 0; i < n; i++) (*out_values)[i] = reqs[i]->out_value;
}
