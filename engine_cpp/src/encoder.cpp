#include "encoder.hpp"
#include "chess_position.hpp"
#include "bits.hpp"
#include "canonical.hpp"

namespace encoder {

namespace {

// Writes `st`'s 12 piece-planes starting at `base` (base -> plane 0 of the block).
void write_piece_planes(const BoardState& st, float* base) {
    for (int plane = 0; plane < 12; plane++) {
        Bitboard b = st.pieces[plane];
        while (b) {
            int sq = pop_lsb(&b);
            base[plane * 64 + sq] = 1.0f;
        }
    }
}

// Writes the current block's 18 planes (12 pieces + turn + 4 castling + EP)
// starting at `base`. The caller has already zeroed the buffer.
void write_current_block(const BoardState& st, float* base) {
    write_piece_planes(st, base);

    // Plane 12: turn (1.0 if White to move)
    if (st.side_to_move == 0)
        for (int i = 0; i < 64; i++) base[12 * 64 + i] = 1.0f;

    // Planes 13-16: castling (K, Q, k, q)
    if (st.castling & 8) for (int i = 0; i < 64; i++) base[13 * 64 + i] = 1.0f;
    if (st.castling & 4) for (int i = 0; i < 64; i++) base[14 * 64 + i] = 1.0f;
    if (st.castling & 2) for (int i = 0; i < 64; i++) base[15 * 64 + i] = 1.0f;
    if (st.castling & 1) for (int i = 0; i < 64; i++) base[16 * 64 + i] = 1.0f;

    // Plane 17: en passant (whole column)
    if (st.ep_square != -1) {
        int ep_file = st.ep_square % 8;
        for (int r = 0; r < 8; r++) base[17 * 64 + (r * 8) + ep_file] = 1.0f;
    }
}

}  // namespace

void encode_current_only(const BoardState& st, std::array<float, feature::FEATURE_SIZE>* out) {
    out->fill(0.0f);
    write_current_block(st, out->data() + feature::OFF_CURRENT * 64);
}

void encode_position(const ChessPosition& pos, std::array<float, feature::FEATURE_SIZE>* out) {
    auto& d = *out;
    d.fill(0.0f);
    const BoardState& cur = pos.state();

    // Current block (18 planes).
    write_current_block(cur, d.data() + feature::OFF_CURRENT * 64);

    // History: HISTORY_LEN past positions, 12 piece-planes each (from most
    // recent). Missing positions (before the start of the line) stay zero.
    for (int k = 0; k < feature::HISTORY_LEN; k++) {
        const BoardState* h = pos.history_at(k);
        if (h) write_piece_planes(*h, d.data() + (feature::OFF_HISTORY + k * feature::PIECE_PLANES) * 64);
    }

    // Repetitions (broadcast): plane A = current position already seen >=1 time, plane B = >=2.
    int reps = pos.repetition_count();
    if (reps >= 1) for (int i = 0; i < 64; i++) d[(feature::OFF_REPETITION + 0) * 64 + i] = 1.0f;
    if (reps >= 2) for (int i = 0; i < 64; i++) d[(feature::OFF_REPETITION + 1) * 64 + i] = 1.0f;

    // 50-move counter (broadcast): halfmove_clock/100.
    float fifty = static_cast<float>(cur.halfmove_clock) / 100.0f;
    for (int i = 0; i < 64; i++) d[feature::OFF_FIFTY * 64 + i] = fifty;
}

void encode_position_stm(const ChessPosition& pos, std::array<float, feature::FEATURE_SIZE>* out) {
    encode_position(pos, out);
    // Canonicalizes the whole stack only if it's Black to move (side_to_move == 1).
    if (pos.state().side_to_move == 1)
        canonical::canonicalize_stm(*out);
}

}  // namespace encoder
