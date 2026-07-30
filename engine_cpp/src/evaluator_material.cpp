#include "evaluator_material.hpp"
#include "encoder.hpp"
#include "bits.hpp"
#include "untried_pool.hpp"
#include <cmath>
#include <cstdlib>
#include "feature_config.hpp"

namespace {
float piece_value(int abs_piece) {
    switch (abs_piece) {
        case 1: return 1.0f;  // pawn
        case 2: return 3.0f;  // knight
        case 3: return 3.0f;  // bishop
        case 4: return 5.0f;  // rook
        case 5: return 9.0f;  // queen
        default: return 0.0f; // king: doesn't count toward material
    }
}
}  // namespace

void MaterialEvaluator::expand(MCTSNode* node, const ChessPosition& pos) {
    auto legal = pos.legal_moves();
    node->capacity_untried = std::max(1, legal.count);
    node->untried = untried_pool::alloc(node->capacity_untried);
    node->num_untried = legal.count;
    float prior = legal.count > 0 ? 1.0f / static_cast<float>(legal.count) : 0.0f;
    for (int i = 0; i < legal.count; i++) {
        node->untried[i].move = index_to_move(legal.moves[i]);
        node->untried[i].prior = prior;
        node->untried[i].repeat_penalty = 0.0f;
    }
    node->expanded = true;
}

bool MaterialEvaluator::expand_and_evaluate(MCTSNode* node, const ChessPosition& pos,
                                             int root_perspective, float* out_value) {
    expand(node, pos);
    float v_white = material_value_white_pov(pos);
    *out_value = (root_perspective == 1) ? v_white : -v_white;
    return true;
}

float MaterialEvaluator::evaluate(const ChessPosition& pos, int root_perspective) {
    float v_white = material_value_white_pov(pos);
    return (root_perspective == 1) ? v_white : -v_white;
}

float MaterialEvaluator::material_value_white_pov(const ChessPosition& pos) const {
    const BoardState& st = pos.state();
    float score = 0.0f;
    for (int i = 0; i < 6; i++) {
        Bitboard b = st.pieces[i];
        while (b) { pop_lsb(&b); score += piece_value(i + 1); }
    }
    for (int i = 6; i < 12; i++) {
        Bitboard b = st.pieces[i];
        while (b) { pop_lsb(&b); score -= piece_value(i - 5); }
    }
    return std::tanh(score / 10.0f);  // arbitrary scale to stay within [-1,1]
}

std::array<float, feature::FEATURE_SIZE> MaterialEvaluator::extract_features(const ChessPosition& pos) {
    std::array<float, feature::FEATURE_SIZE> feats{};
    encoder::encode_current_only(pos.state(), &feats);
    return feats;
}

void MaterialEvaluator::evaluate_many(const std::vector<std::array<float, feature::FEATURE_SIZE>>& features,
                                       const std::vector<int8_t>& /*leaf_stm*/,
                                       int root_perspective, std::vector<float>* out_values) {
    // leaf_stm ignored: the material (ABSOLUTE planes 0-11, extract_features
    // doesn't canonicalize for this evaluator) is already relative to White,
    // so the conversion to root_perspective uses sign(root_perspective) as
    // always. Deliberately does NOT use ChessPosition: in run_sims_batched
    // the position has already been "popped" by the time evaluate_many is
    // called (same order as the original: feature extraction at the leaf,
    // batched evaluation afterwards). The material must therefore be decoded
    // from planes 0-11 of the features themselves — exactly the constraint a
    // real NN backend also has, useful to validate that this invariant holds.
    out_values->resize(features.size());
    for (size_t i = 0; i < features.size(); i++) {
        const auto& f = features[i];
        float score = 0.0f;
        for (int plane = 0; plane < 6; plane++) {
            float cnt = 0.0f;
            for (int sq = 0; sq < 64; sq++) cnt += f[plane * 64 + sq];
            score += cnt * piece_value(plane + 1);
        }
        for (int plane = 6; plane < 12; plane++) {
            float cnt = 0.0f;
            for (int sq = 0; sq < 64; sq++) cnt += f[plane * 64 + sq];
            score -= cnt * piece_value(plane - 5);
        }
        float v_white = std::tanh(score / 10.0f);
        (*out_values)[i] = (root_perspective == 1) ? v_white : -v_white;
    }
}
