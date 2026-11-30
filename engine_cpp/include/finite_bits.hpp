#pragma once
#include <cstdint>
#include <cstring>

// The engine is built with -ffast-math (CMakeLists.txt), which lets the
// compiler assume that no float is ever NaN or infinite: std::isfinite(x) is
// folded to true, so a guard written with it disappears from the binary.
// These read the exponent bits instead (all ones = inf or NaN), which the
// compiler cannot fold away.
inline bool finite_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

inline bool all_finite_bits(const float* p, int n) {
    bool ok = true;
    for (int i = 0; i < n; i++) ok &= finite_bits(p[i]);
    return ok;
}
