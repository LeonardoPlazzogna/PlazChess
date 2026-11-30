#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include "feature_config.hpp"
#include "move.hpp"

// Worker <-> inference thread contract. No second queue for responses:
// each request carries its own destination buffers, owned by the calling
// worker, and an atomic flag for notification.
struct InferenceRequest {
    alignas(64) float features[feature::FEATURE_SIZE] = {};

    // Legal moves of the position (idx = from_square*64 + to_square, same
    // encoding as move_to_index()). n_legal==0 => "value only" request
    // (equivalent to value_many_features, used for LEAF_NEEDS_EVAL leaves
    // reached at max depth, already expanded earlier).
    // NB: the indices in legal_from_to stay in ABSOLUTE coordinates (so
    // fill_node_from_request derives the absolute moves for the MCTS tree
    // from them). If canonical_flip is true, gathering the policy from the
    // network's logits (postprocess_and_write) converts them on the fly to
    // the canonical frame, because the network is trained/evaluated on
    // canonicalized features (see canonical.hpp).
    uint16_t legal_from_to[256] = {};
    uint16_t n_legal = 0;
    int8_t perspective = 1;  // +1 / -1, like root_perspective
    bool canonical_flip = false;  // true if the encoded position has Black to move
    // Bit k set: legal_from_to[k] is a promotion and its piece is chosen by
    // the network's promotion head (see postprocess_and_write). Set only
    // with --underpromotion; without it every promotion is a queen and all
    // the bits stay 0.
    uint64_t promotion_bits[4] = {};

    // Output buffers, written by the inference thread before notifying.
    float out_probs[256] = {};  // aligned with legal_from_to, masked softmax already applied
    float out_value = 0.0f;
    // The moves-left head: plies to the end of the game from this position,
    // -1 when the backend has no such output.
    float out_moves_left = -1.0f;

    std::atomic<bool> ready{false};
    // Worker <-> inference thread synchronization (see wait_ready/mark_ready).
    std::mutex m;
    std::condition_variable cv;
};

// Waiting for/signaling the result via std::condition_variable: no lost
// wakeups (the predicate is rechecked under the lock), a real block (no
// spinning), and precise wakeup on every platform, without depending on
// timer resolution.
inline void wait_ready(InferenceRequest* req) {
    if (req->ready.load(std::memory_order_acquire)) return;  // fast path: already ready
    std::unique_lock<std::mutex> lk(req->m);
    req->cv.wait(lk, [req] { return req->ready.load(std::memory_order_acquire); });
}

// As wait_ready, for at most timeout: false if the result has not arrived.
inline bool wait_ready_for(InferenceRequest* req, std::chrono::milliseconds timeout) {
    if (req->ready.load(std::memory_order_acquire)) return true;
    std::unique_lock<std::mutex> lk(req->m);
    return req->cv.wait_for(lk, timeout, [req] { return req->ready.load(std::memory_order_acquire); });
}

// Signals that the request is ready (called by the inference thread AFTER
// writing the out_* buffers). The store under the lock + the predicate
// recheck under the lock in wait_ready guarantee no lost wakeups; the
// release-store makes the out_* buffers visible to the worker.
inline void mark_ready(InferenceRequest* req) {
    {
        std::lock_guard<std::mutex> lk(req->m);
        req->ready.store(true, std::memory_order_release);
    }
    req->cv.notify_one();
}

// Interface to the actual neural model — decouples InferenceEngine
// (concurrency/batching, backend-agnostic) from the library used for the
// forward pass (LibTorch in production, a mock backend for concurrency
// tests that must run without a GPU).
class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    // features: contiguous [n, feature::INPUT_PLANES, 8, 8]. Writes:
    //   out_from_logits [n, 64], out_delta_logits [n, 64, 64], out_values [n]
    // Same output contract as model.py::PolicyValueNetFactored.forward().
    virtual void forward(const float* features, int n, float* out_from_logits,
                          float* out_delta_logits, float* out_values) = 0;

    // As forward, plus the promotion head of a network that has one (its 4th
    // output, after the value): writes out_promo_logits [n, 8, 3, 4] and
    // returns true. Indexed, in the canonical frame (a pawn of the side to
    // move going from rank 7 to rank 8), by the pawn's file, the direction
    // (to-file - from-file + 1: 0 captures toward the a-file, 1 straight, 2
    // toward the h-file) and the piece (0 queen, 1 rook, 2 bishop, 3 knight,
    // as Move::promo). A network without the head writes nothing there and
    // returns false; that is the default.
    virtual bool forward_with_promo(const float* features, int n, float* out_from_logits, float* out_delta_logits,
                                    float* out_values, float* /*out_promo_logits*/) {
        forward(features, n, out_from_logits, out_delta_logits, out_values);
        return false;
    }

    // The moves-left head of the last forward pass, [n], or nullptr when the
    // backend does not give it (the default). Read by the inference thread
    // right after the forward pass, before the next.
    virtual const float* last_moves_left() const { return nullptr; }
};
