#include "zobrist.hpp"
#include "bits.hpp"

namespace zobrist {

uint64_t Z_PIECES[12][64];
uint64_t Z_CASTLING[16];
uint64_t Z_EP[65];
uint64_t Z_SIDE;

namespace {
// Same xorshift64 as the C prototype (deterministic, fixed seed: the Zobrist
// keys only need to be well-distributed, not "random" run-to-run — same
// choice as the original engine).
uint64_t xorshift64(uint64_t* state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}
}  // namespace

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    uint64_t rng_state = 123456789ULL;
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++) Z_PIECES[p][s] = xorshift64(&rng_state);
    for (int c = 0; c < 16; c++) Z_CASTLING[c] = xorshift64(&rng_state);
    for (int s = 0; s < 65; s++) Z_EP[s] = xorshift64(&rng_state);
    Z_SIDE = xorshift64(&rng_state);
}

uint64_t compute_zkey(const BoardState& st) {
    uint64_t k = 0;
    for (int i = 0; i < 12; i++) {
        Bitboard b = st.pieces[i];
        while (b) {
            int sq = pop_lsb(&b);
            k ^= Z_PIECES[i][sq];
        }
    }
    k ^= Z_CASTLING[st.castling];
    if (st.side_to_move == 1) k ^= Z_SIDE;
    k ^= (st.ep_square != -1) ? Z_EP[st.ep_square] : Z_EP[64];
    return k;
}

}  // namespace zobrist
