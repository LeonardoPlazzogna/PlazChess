#include "movegen.hpp"
#include "move.hpp"
#include "bits.hpp"
#include <immintrin.h>
#include <cstring>
#include <cstdlib>

namespace movegen {

namespace {

constexpr Bitboard MASK_RANK_3 = 0x0000000000FF0000ULL;
constexpr Bitboard MASK_RANK_6 = 0x0000FF0000000000ULL;

Bitboard KNIGHT_ATTACKS[64];
Bitboard KING_ATTACKS[64];
Bitboard PAWN_ATTACKS[2][64];  // [side][square]

Bitboard ROOK_MASKS[64];
Bitboard BISHOP_MASKS[64];
Bitboard* ROOK_ATTACKS[64];
Bitboard* BISHOP_ATTACKS[64];
Bitboard ROOK_TABLE[102400];
Bitboard BISHOP_TABLE[20480];

Bitboard generate_sliding_attacks_slow(int piece_type, int sq, Bitboard occ) {
    Bitboard attacks = 0;
    int r = sq / 8, c = sq % 8;
    if (piece_type == 3 || piece_type == 4) {
        for (int i = r + 1; i < 8; i++) { Bitboard b = (1ULL << (i * 8 + c)); attacks |= b; if (occ & b) break; }
        for (int i = r - 1; i >= 0; i--) { Bitboard b = (1ULL << (i * 8 + c)); attacks |= b; if (occ & b) break; }
        for (int i = c + 1; i < 8; i++) { Bitboard b = (1ULL << (r * 8 + i)); attacks |= b; if (occ & b) break; }
        for (int i = c - 1; i >= 0; i--) { Bitboard b = (1ULL << (r * 8 + i)); attacks |= b; if (occ & b) break; }
    }
    if (piece_type == 2 || piece_type == 4) {
        for (int i = 1; r + i < 8 && c + i < 8; i++) { Bitboard b = (1ULL << ((r + i) * 8 + c + i)); attacks |= b; if (occ & b) break; }
        for (int i = 1; r + i < 8 && c - i >= 0; i++) { Bitboard b = (1ULL << ((r + i) * 8 + c - i)); attacks |= b; if (occ & b) break; }
        for (int i = 1; r - i >= 0 && c + i < 8; i++) { Bitboard b = (1ULL << ((r - i) * 8 + c + i)); attacks |= b; if (occ & b) break; }
        for (int i = 1; r - i >= 0 && c - i >= 0; i++) { Bitboard b = (1ULL << ((r - i) * 8 + c - i)); attacks |= b; if (occ & b) break; }
    }
    return attacks;
}

}  // namespace

Bitboard get_sliding_attacks(int piece_type, int sq, Bitboard occ) {
    if (piece_type == 3) {
        return ROOK_ATTACKS[sq][_pext_u64(occ, ROOK_MASKS[sq])];
    } else if (piece_type == 2) {
        return BISHOP_ATTACKS[sq][_pext_u64(occ, BISHOP_MASKS[sq])];
    } else if (piece_type == 4) {
        return ROOK_ATTACKS[sq][_pext_u64(occ, ROOK_MASKS[sq])] |
               BISHOP_ATTACKS[sq][_pext_u64(occ, BISHOP_MASKS[sq])];
    }
    return 0;
}

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    // Knight Jumps
    static const int knight_dr[] = {1, 1, 2, 2, -1, -1, -2, -2};
    static const int knight_dc[] = {2, -2, 1, -1, 2, -2, 1, -1};
    for (int s = 0; s < 64; s++) {
        Bitboard b = 0;
        int r = s / 8, c = s % 8;
        for (int i = 0; i < 8; i++) {
            int nr = r + knight_dr[i], nc = c + knight_dc[i];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) b |= (1ULL << (nr * 8 + nc));
        }
        KNIGHT_ATTACKS[s] = b;
    }

    // King Moves
    static const int king_dr[] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int king_dc[] = {-1, 0, 1, -1, 1, -1, 0, 1};
    for (int s = 0; s < 64; s++) {
        Bitboard b = 0;
        int r = s / 8, c = s % 8;
        for (int i = 0; i < 8; i++) {
            int nr = r + king_dr[i], nc = c + king_dc[i];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) b |= (1ULL << (nr * 8 + nc));
        }
        KING_ATTACKS[s] = b;
    }

    // Pawn Attacks
    for (int s = 0; s < 64; s++) {
        int r = s / 8, c = s % 8;
        Bitboard w = 0;
        if (r < 7) {
            if (c > 0) w |= (1ULL << ((r + 1) * 8 + c - 1));
            if (c < 7) w |= (1ULL << ((r + 1) * 8 + c + 1));
        }
        PAWN_ATTACKS[0][s] = w;
        Bitboard bl = 0;
        if (r > 0) {
            if (c > 0) bl |= (1ULL << ((r - 1) * 8 + c - 1));
            if (c < 7) bl |= (1ULL << ((r - 1) * 8 + c + 1));
        }
        PAWN_ATTACKS[1][s] = bl;
    }

    // PEXT Tables
    int rook_offset = 0, bishop_offset = 0;
    for (int s = 0; s < 64; s++) {
        int r = s / 8, c = s % 8;
        Bitboard r_mask = 0;
        for (int i = r + 1; i < 7; i++) r_mask |= (1ULL << (i * 8 + c));
        for (int i = r - 1; i > 0; i--) r_mask |= (1ULL << (i * 8 + c));
        for (int i = c + 1; i < 7; i++) r_mask |= (1ULL << (r * 8 + i));
        for (int i = c - 1; i > 0; i--) r_mask |= (1ULL << (r * 8 + i));
        ROOK_MASKS[s] = r_mask;
        ROOK_ATTACKS[s] = &ROOK_TABLE[rook_offset];
        int r_bits = static_cast<int>(_mm_popcnt_u64(r_mask)), r_size = 1 << r_bits;
        for (int i = 0; i < r_size; i++) {
            Bitboard occ = _pdep_u64(i, r_mask);
            ROOK_ATTACKS[s][i] = generate_sliding_attacks_slow(3, s, occ);
        }
        rook_offset += r_size;

        Bitboard b_mask = 0;
        for (int i = 1; r + i < 7 && c + i < 7; i++) b_mask |= (1ULL << ((r + i) * 8 + c + i));
        for (int i = 1; r + i < 7 && c - i > 0; i++) b_mask |= (1ULL << ((r + i) * 8 + c - i));
        for (int i = 1; r - i > 0 && c + i < 7; i++) b_mask |= (1ULL << ((r - i) * 8 + c + i));
        for (int i = 1; r - i > 0 && c - i > 0; i++) b_mask |= (1ULL << ((r - i) * 8 + c - i));
        BISHOP_MASKS[s] = b_mask;
        BISHOP_ATTACKS[s] = &BISHOP_TABLE[bishop_offset];
        int b_bits = static_cast<int>(_mm_popcnt_u64(b_mask)), b_size = 1 << b_bits;
        for (int i = 0; i < b_size; i++) {
            Bitboard occ = _pdep_u64(i, b_mask);
            BISHOP_ATTACKS[s][i] = generate_sliding_attacks_slow(2, s, occ);
        }
        bishop_offset += b_size;
    }
}

bool is_square_attacked(const BoardState& st, int sq, int attacker_side) {
    Bitboard occ = st.colors[0] | st.colors[1];
    int offset = attacker_side * 6;
    if (PAWN_ATTACKS[1 - attacker_side][sq] & st.pieces[offset + 0]) return true;
    if (KNIGHT_ATTACKS[sq] & st.pieces[offset + 1]) return true;
    if (KING_ATTACKS[sq] & st.pieces[offset + 5]) return true;
    if (get_sliding_attacks(3, sq, occ) & (st.pieces[offset + 3] | st.pieces[offset + 4])) return true;
    if (get_sliding_attacks(2, sq, occ) & (st.pieces[offset + 2] | st.pieces[offset + 4])) return true;
    return false;
}

bool in_check(const BoardState& st, int side) {
    int k_sq = get_lsb(st.pieces[side * 6 + 5]);
    if (k_sq == -1) return true;
    return is_square_attacked(st, k_sq, 1 - side);
}

namespace {
// "Light" copy of only pieces[]/colors[] (112 bytes), used by
// test_move_legality instead of a full BoardState (~140 bytes with scalar
// fields — castling/halfmove_clock/fullmove_number/zkey — that
// in_check/is_square_attacked never read). test_move_legality is the move
// generator's hottest function (called for EVERY candidate pseudo-legal
// move, not just the legal ones: generate_legal_moves/has_legal_moves each
// make dozens of calls per single position), so avoiding the copy of unused
// fields is a real saving directly proportional to the position's branching
// factor.
struct RawBoard {
    Bitboard pieces[12];
    Bitboard colors[2];
};

inline int get_piece_at_raw(const RawBoard& b, int sq) {
    Bitboard mask = (1ULL << sq);
    if (!(mask & (b.colors[0] | b.colors[1]))) return 0;
    int side = (mask & b.colors[1]) ? 1 : 0;
    int offset = side * 6;
    for (int i = 0; i < 6; i++)
        if (b.pieces[offset + i] & mask) return (side == 0) ? (i + 1) : -(i + 1);
    return 0;
}

bool is_square_attacked_raw(const RawBoard& b, int sq, int attacker_side) {
    Bitboard occ = b.colors[0] | b.colors[1];
    int offset = attacker_side * 6;
    if (PAWN_ATTACKS[1 - attacker_side][sq] & b.pieces[offset + 0]) return true;
    if (KNIGHT_ATTACKS[sq] & b.pieces[offset + 1]) return true;
    if (KING_ATTACKS[sq] & b.pieces[offset + 5]) return true;
    if (get_sliding_attacks(3, sq, occ) & (b.pieces[offset + 3] | b.pieces[offset + 4])) return true;
    if (get_sliding_attacks(2, sq, occ) & (b.pieces[offset + 2] | b.pieces[offset + 4])) return true;
    return false;
}

bool in_check_raw(const RawBoard& b, int side) {
    int k_sq = get_lsb(b.pieces[side * 6 + 5]);
    if (k_sq == -1) return true;
    return is_square_attacked_raw(b, k_sq, 1 - side);
}
}  // namespace

bool test_move_legality(const BoardState& st, int fr, int fc, int tr, int tc) {
    RawBoard cp;
    std::memcpy(cp.pieces, st.pieces, sizeof(cp.pieces));
    cp.colors[0] = st.colors[0];
    cp.colors[1] = st.colors[1];

    int side = st.side_to_move, fs = fr * 8 + fc, ts = tr * 8 + tc;
    int p = get_piece_at_raw(cp, fs);
    clear_bit(&cp.pieces[(std::abs(p) - 1) + (p > 0 ? 0 : 6)], fs);
    clear_bit(&cp.colors[side], fs);
    int cap = get_piece_at_raw(cp, ts);
    if (cap) {
        clear_bit(&cp.pieces[(std::abs(cap) - 1) + (cap > 0 ? 0 : 6)], ts);
        clear_bit(&cp.colors[1 - side], ts);
    }
    if (std::abs(p) == 1 && ts == st.ep_square && !cap && fc != tc) {
        int cs = (side == 0) ? ts - 8 : ts + 8;
        clear_bit(&cp.pieces[side == 0 ? 6 : 0], cs);
        clear_bit(&cp.colors[1 - side], cs);
    }
    int np = ((std::abs(p) == 1) && (tr == 0 || tr == 7)) ? ((side == 0) ? 4 : 10)
                                                            : ((std::abs(p) - 1) + (p > 0 ? 0 : 6));
    set_bit(&cp.pieces[np], ts);
    set_bit(&cp.colors[side], ts);

    if (std::abs(p) == 6 && std::abs(fc - tc) == 2) {
        if (in_check(st, side)) return false;
        RawBoard no_king_st;
        std::memcpy(no_king_st.pieces, st.pieces, sizeof(no_king_st.pieces));
        no_king_st.colors[0] = st.colors[0];
        no_king_st.colors[1] = st.colors[1];
        clear_bit(&no_king_st.pieces[(side == 0) ? 5 : 11], fs);
        clear_bit(&no_king_st.colors[side], fs);
        int mid = (tc > fc) ? tr * 8 + 5 : tr * 8 + 3;
        if (is_square_attacked_raw(no_king_st, mid, 1 - side) || is_square_attacked_raw(no_king_st, ts, 1 - side))
            return false;
        int r1, r2, ri = (side == 0) ? 3 : 9;
        if (tc > fc) { r1 = tr * 8 + 7; r2 = tr * 8 + 5; } else { r1 = tr * 8 + 0; r2 = tr * 8 + 3; }
        clear_bit(&cp.pieces[ri], r1); clear_bit(&cp.colors[side], r1);
        set_bit(&cp.pieces[ri], r2); set_bit(&cp.colors[side], r2);
    }
    return !in_check_raw(cp, side);
}

bool has_legal_moves(const BoardState& st) {
    int side = st.side_to_move, off = side * 6;
    Bitboard us = st.colors[side], them = st.colors[1 - side], occ = us | them;
    Bitboard p = st.pieces[off + 0];
    int fw = (side == 0) ? 8 : -8;

    Bitboard s = (side == 0) ? (p << 8) : (p >> 8);
    s &= ~occ;
    Bitboard b = s;
    while (b) { int t = pop_lsb(&b); if (test_move_legality(st, (t - fw) / 8, (t - fw) % 8, t / 8, t % 8)) return true; }

    Bitboard d = (side == 0) ? ((s & MASK_RANK_3) << 8) : ((s & MASK_RANK_6) >> 8);
    d &= ~occ;
    b = d;
    while (b) { int t = pop_lsb(&b); if (test_move_legality(st, (t - 2 * fw) / 8, (t - 2 * fw) % 8, t / 8, t % 8)) return true; }

    b = p;
    while (b) {
        int f = pop_lsb(&b);
        Bitboard att = PAWN_ATTACKS[side][f] & them;
        if (st.ep_square != -1 && (PAWN_ATTACKS[side][f] & (1ULL << st.ep_square))) att |= (1ULL << st.ep_square);
        while (att) { int t = pop_lsb(&att); if (test_move_legality(st, f / 8, f % 8, t / 8, t % 8)) return true; }
    }

    for (int pt = 1; pt <= 4; pt++) {
        b = st.pieces[off + pt];
        while (b) {
            int f = pop_lsb(&b);
            Bitboard t = (pt == 1 ? KNIGHT_ATTACKS[f] : get_sliding_attacks(pt, f, occ)) & ~us;
            while (t) { int to = pop_lsb(&t); if (test_move_legality(st, f / 8, f % 8, to / 8, to % 8)) return true; }
        }
    }

    b = st.pieces[off + 5];
    int k_sq = get_lsb(b);
    if (k_sq != -1) {
        Bitboard t = KING_ATTACKS[k_sq] & ~us;
        while (t) { int to = pop_lsb(&t); if (test_move_legality(st, k_sq / 8, k_sq % 8, to / 8, to % 8)) return true; }
        int row = (side == 0) ? 0 : 7;
        if ((st.castling & ((side == 0) ? 8 : 2)) && !check_bit(occ, row * 8 + 5) && !check_bit(occ, row * 8 + 6))
            if (test_move_legality(st, row, 4, row, 6)) return true;
        if ((st.castling & ((side == 0) ? 4 : 1)) && !check_bit(occ, row * 8 + 3) && !check_bit(occ, row * 8 + 2) && !check_bit(occ, row * 8 + 1))
            if (test_move_legality(st, row, 4, row, 2)) return true;
    }
    return false;
}

namespace {
bool g_underpromotion = false;
}  // namespace

void set_underpromotion(bool on) { g_underpromotion = on; }
bool underpromotion() { return g_underpromotion; }

LegalMoveList generate_legal_moves(const BoardState& st) {
    LegalMoveList out;
    int side = st.side_to_move, off = side * 6;
    Bitboard us = st.colors[side], them = st.colors[1 - side], occ = us | them;

    auto add = [&](int f, int t) {
        if (test_move_legality(st, f / 8, f % 8, t / 8, t % 8))
            out.moves[out.count++] = static_cast<uint16_t>(f * 64 + t);
    };
    // A pawn move: onto the last rank the queen promotion keeps the plain
    // index and, when on, the underpromotions follow it (their piece in bits
    // 12-13). The piece never changes whether the move is legal.
    auto add_pawn = [&](int f, int t) {
        if (!test_move_legality(st, f / 8, f % 8, t / 8, t % 8)) return;
        const uint16_t idx = static_cast<uint16_t>(f * 64 + t);
        out.moves[out.count++] = idx;
        if (g_underpromotion && (t >= 56 || t < 8))
            for (int k = PROMO_ROOK; k <= PROMO_KNIGHT; k++)
                out.moves[out.count++] = static_cast<uint16_t>(idx | (k << 12));
    };

    Bitboard p = st.pieces[off + 0];
    int fw = (side == 0) ? 8 : -8;
    Bitboard s = (side == 0) ? (p << 8) : (p >> 8);
    s &= ~occ;
    Bitboard b = s;
    while (b) { int t = pop_lsb(&b); add_pawn(t - fw, t); }

    Bitboard d = (side == 0) ? ((s & MASK_RANK_3) << 8) : ((s & MASK_RANK_6) >> 8);
    d &= ~occ;
    b = d;
    while (b) { int t = pop_lsb(&b); add(t - 2 * fw, t); }

    b = p;
    while (b) {
        int f = pop_lsb(&b);
        Bitboard att = PAWN_ATTACKS[side][f] & them;
        if (st.ep_square != -1 && (PAWN_ATTACKS[side][f] & (1ULL << st.ep_square))) att |= (1ULL << st.ep_square);
        while (att) { int t = pop_lsb(&att); add_pawn(f, t); }
    }

    for (int pt = 1; pt <= 4; pt++) {
        b = st.pieces[off + pt];
        while (b) {
            int f = pop_lsb(&b);
            Bitboard t = (pt == 1 ? KNIGHT_ATTACKS[f] : get_sliding_attacks(pt, f, occ)) & ~us;
            while (t) { int to = pop_lsb(&t); add(f, to); }
        }
    }

    b = st.pieces[off + 5];
    int k = get_lsb(b);
    if (k != -1) {
        Bitboard t = KING_ATTACKS[k] & ~us;
        while (t) { int to = pop_lsb(&t); add(k, to); }
        int row = (side == 0) ? 0 : 7;
        if ((st.castling & ((side == 0) ? 8 : 2)) && !check_bit(occ, row * 8 + 5) && !check_bit(occ, row * 8 + 6))
            add(row * 8 + 4, row * 8 + 6);
        if ((st.castling & ((side == 0) ? 4 : 1)) && !check_bit(occ, row * 8 + 3) && !check_bit(occ, row * 8 + 2) && !check_bit(occ, row * 8 + 1))
            add(row * 8 + 4, row * 8 + 2);
    }
    return out;
}

}  // namespace movegen
