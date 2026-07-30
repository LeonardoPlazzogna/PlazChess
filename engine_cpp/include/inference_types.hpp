#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include "feature_config.hpp"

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
    int8_t perspective = 1;  // +1 / -1, like root_perspective in the original
    bool canonical_flip = false;  // true if the encoded position has Black to move

    // Output buffers, written by the inference thread before notifying.
    float out_probs[256] = {};  // aligned with legal_from_to, masked softmax already applied
    float out_value = 0.0f;

    std::atomic<bool> ready{false};
    // Worker <-> inference thread synchronization (see wait_ready/mark_ready).
    std::mutex m;
    std::condition_variable cv;
};

// Waiting for/signaling the result via std::condition_variable.
//
// FIXED BUG: std::atomic<bool>::wait/notify used to be used (store(true)+
// notify_one on the inference side, wait(false) on the worker side). That
// mechanism LOST wakeups: the worker stayed blocked FOREVER in wait() even
// though ready==true — deterministically reproduced with FakeBackend
// (self-play hanging after a few moves). A first polling-based fix worked
// but was very slow on Windows (sleep_for(50us) -> ~15ms due to timer
// granularity). condition_variable is the right choice: a mature primitive
// (no lost wakeups, the predicate is rechecked under the lock), a real block
// (no spinning/wasted CPU), and precise wakeup on EVERY platform, without
// depending on timer resolution.
inline void wait_ready(InferenceRequest* req) {
    if (req->ready.load(std::memory_order_acquire)) return;  // fast path: already ready
    std::unique_lock<std::mutex> lk(req->m);
    req->cv.wait(lk, [req] { return req->ready.load(std::memory_order_acquire); });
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
};
