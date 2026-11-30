#pragma once
#include <sys/types.h>

#include <string>
#include <utility>
#include <vector>

// A UCI chess engine (Stockfish, for the long run's external scale) run as a
// child process and driven through two pipes: the moves of the game so far
// go in, its best move comes out. Every reply is awaited with a timeout, so
// a hung or dead engine fails its game instead of the whole match.
class UciEngine {
public:
    UciEngine() = default;
    ~UciEngine();
    UciEngine(const UciEngine&) = delete;
    UciEngine& operator=(const UciEngine&) = delete;

    // Starts the engine, waits for "uciok", sets the options ("setoption
    // name K value V") and waits for "readyok". false and *err on failure.
    bool start(const std::string& path, const std::vector<std::pair<std::string, std::string>>& options,
               std::string* err);
    // "ucinewgame", then "isready" until "readyok".
    bool new_game(std::string* err);
    // "position startpos moves ..." and "go <go_args>": *bestmove gets the
    // reply's move ("e2e4", "e7e8q"). false on a timeout, a dead engine or
    // no move ("(none)").
    bool best_move(const std::vector<std::string>& moves_uci, const std::string& go_args, std::string* bestmove,
                   std::string* err);
    // "quit", then kill if it has not exited within two seconds.
    void stop();

private:
    bool send(const std::string& line);
    bool read_line(std::string* line, int timeout_ms);
    bool wait_for(const std::string& prefix, int timeout_ms, std::string* line, std::string* err);

    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    std::string buffer_;
};
