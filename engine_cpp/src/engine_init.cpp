#include "engine_init.hpp"
#include "zobrist.hpp"
#include "movegen.hpp"

void init_engine_tables() {
    zobrist::init();
    movegen::init();
}
