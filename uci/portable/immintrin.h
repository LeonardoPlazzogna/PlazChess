// Stands in for <immintrin.h> where the processor may lack BMI2: the three
// intrinsics movegen.cpp uses, in plain C++ (a loop over the mask's bits).
// Only builds that put uci/portable on the include path see this file
// (build.sh and build_linux.sh with an ARCH other than x86-64-v3). The
// compiler's own <immintrin.h> comes first, then macros send movegen.cpp's
// three calls here.
#pragma once
#include_next <immintrin.h>

// the bits of src selected by mask, packed into the low bits
static inline unsigned long long plaz_pext_u64(unsigned long long src, unsigned long long mask) {
    unsigned long long out = 0;
    for (unsigned long long bit = 1; mask != 0; bit <<= 1) {
        if (src & mask & (~mask + 1)) out |= bit;
        mask &= mask - 1;
    }
    return out;
}

// the low bits of src, spread out over the set bits of mask
static inline unsigned long long plaz_pdep_u64(unsigned long long src, unsigned long long mask) {
    unsigned long long out = 0;
    for (unsigned long long bit = 1; mask != 0; bit <<= 1) {
        if (src & bit) out |= mask & (~mask + 1);
        mask &= mask - 1;
    }
    return out;
}

static inline long long plaz_popcnt_u64(unsigned long long x) { return __builtin_popcountll(x); }

#define _pext_u64 plaz_pext_u64
#define _pdep_u64 plaz_pdep_u64
#define _mm_popcnt_u64 plaz_popcnt_u64
