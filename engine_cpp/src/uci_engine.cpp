#include "uci_engine.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <thread>

extern char** environ;

UciEngine::~UciEngine() { stop(); }

bool UciEngine::start(const std::string& path, const std::vector<std::pair<std::string, std::string>>& options,
                      std::string* err) {
    // in: this process writes the engine's stdin; out: the engine's stdout,
    // read by this process. O_CLOEXEC so engines started by other threads do
    // not inherit these pipes; dup2 onto 0/1 in the child clears the flag
    // there.
    int in_fd[2], out_fd[2];
    if (pipe2(in_fd, O_CLOEXEC) != 0) {
        *err = std::string("pipe: ") + std::strerror(errno);
        return false;
    }
    if (pipe2(out_fd, O_CLOEXEC) != 0) {
        *err = std::string("pipe: ") + std::strerror(errno);
        close(in_fd[0]);
        close(in_fd[1]);
        return false;
    }
    // posix_spawn rather than fork: the process has CUDA and worker threads.
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_fd[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out_fd[1], 1);
    char* argv[] = {const_cast<char*>(path.c_str()), nullptr};
    int rc = posix_spawn(&pid_, path.c_str(), &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(in_fd[0]);
    close(out_fd[1]);
    if (rc != 0) {
        close(in_fd[1]);
        close(out_fd[0]);
        pid_ = -1;
        *err = "cannot start " + path + ": " + std::strerror(rc);
        return false;
    }
    to_child_ = in_fd[1];
    from_child_ = out_fd[0];

    std::string line;
    if (!send("uci") || !wait_for("uciok", 10000, &line, err)) return false;
    for (const auto& [name, value] : options)
        if (!send("setoption name " + name + " value " + value)) {
            *err = "engine closed its input";
            return false;
        }
    return send("isready") && wait_for("readyok", 10000, &line, err);
}

bool UciEngine::new_game(std::string* err) {
    std::string line;
    if (!send("ucinewgame") || !send("isready")) {
        *err = "engine closed its input";
        return false;
    }
    return wait_for("readyok", 10000, &line, err);
}

bool UciEngine::best_move(const std::vector<std::string>& moves_uci, const std::string& go_args,
                          std::string* bestmove, std::string* err) {
    std::string pos = "position startpos";
    if (!moves_uci.empty()) {
        pos += " moves";
        for (const auto& m : moves_uci) pos += " " + m;
    }
    if (!send(pos) || !send("go " + go_args)) {
        *err = "engine closed its input";
        return false;
    }
    std::string line;
    if (!wait_for("bestmove", 120000, &line, err)) return false;
    // "bestmove e2e4 ponder e7e5"
    size_t a = line.find(' ');
    if (a == std::string::npos) {
        *err = "malformed reply: " + line;
        return false;
    }
    size_t b = line.find(' ', a + 1);
    *bestmove = line.substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1);
    if (*bestmove == "(none)" || bestmove->empty()) {
        *err = "no move: " + line;
        return false;
    }
    return true;
}

void UciEngine::stop() {
    if (pid_ > 0) {
        send("quit");
        bool exited = false;
        for (int i = 0; i < 200 && !exited; i++) {
            int status;
            if (waitpid(pid_, &status, WNOHANG) == pid_) exited = true;
            else std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!exited) {
            kill(pid_, SIGKILL);
            int status;
            waitpid(pid_, &status, 0);
        }
        pid_ = -1;
    }
    if (to_child_ >= 0) close(to_child_);
    if (from_child_ >= 0) close(from_child_);
    to_child_ = from_child_ = -1;
    buffer_.clear();
}

bool UciEngine::send(const std::string& line) {
    if (to_child_ < 0) return false;
    std::string text = line + "\n";
    size_t done = 0;
    while (done < text.size()) {
        ssize_t n = write(to_child_, text.data() + done, text.size() - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;  // EPIPE: the engine died (SIGPIPE is ignored by the caller)
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool UciEngine::read_line(std::string* line, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        size_t nl = buffer_.find('\n');
        if (nl != std::string::npos) {
            *line = buffer_.substr(0, nl);
            if (!line->empty() && line->back() == '\r') line->pop_back();
            buffer_.erase(0, nl + 1);
            return true;
        }
        if (from_child_ < 0) return false;
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0) return false;
        pollfd pfd{from_child_, POLLIN, 0};
        int r = poll(&pfd, 1, static_cast<int>(left.count()));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;  // timeout
        char chunk[4096];
        ssize_t n = read(from_child_, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;  // the engine exited
        buffer_.append(chunk, static_cast<size_t>(n));
    }
}

bool UciEngine::wait_for(const std::string& prefix, int timeout_ms, std::string* line, std::string* err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (left.count() <= 0 || !read_line(line, static_cast<int>(left.count()))) {
            *err = "no \"" + prefix + "\" from the engine within " + std::to_string(timeout_ms / 1000) + " s";
            return false;
        }
        if (line->rfind(prefix, 0) == 0) return true;
    }
}
