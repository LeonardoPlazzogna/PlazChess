#pragma once

// Equivalent of the C prototype's single init_tables() entry point, which used
// to initialize both the Zobrist tables and the attack tables in a single
// call. Here the two responsibilities are split into zobrist::init() and
// movegen::init(), but it must still be called exactly once at startup,
// before constructing any ChessPosition.
void init_engine_tables();
