#pragma once

// Initializes the Zobrist tables (zobrist::init()) and the attack tables
// (movegen::init()). Must be called exactly once at startup, before
// constructing any ChessPosition.
void init_engine_tables();
