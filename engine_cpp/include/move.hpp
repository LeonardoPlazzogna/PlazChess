#pragma once
#include <cstdint>

// Same convention (fr, fc, tr, tc) used throughout the Python project
// (the prototype's Move = Tuple[int,int,int,int]).
struct Move {
    int8_t fr = 0, fc = 0, tr = 0, tc = 0;

    bool operator==(const Move& o) const {
        return fr == o.fr && fc == o.fc && tr == o.tr && tc == o.tc;
    }
};

// idx = from_square*64 + to_square, same encoding as legal_moves_indices()
// in the C prototype and move_to_factored() in its Python wrapper.
inline uint16_t move_to_index(const Move& m) {
    int fs = m.fr * 8 + m.fc;
    int ts = m.tr * 8 + m.tc;
    return static_cast<uint16_t>(fs * 64 + ts);
}

inline Move index_to_move(uint16_t idx) {
    int fs = idx / 64, ts = idx % 64;
    Move m;
    m.fr = static_cast<int8_t>(fs / 8); m.fc = static_cast<int8_t>(fs % 8);
    m.tr = static_cast<int8_t>(ts / 8); m.tc = static_cast<int8_t>(ts % 8);
    return m;
}
