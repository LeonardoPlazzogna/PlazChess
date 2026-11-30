#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "inference_types.hpp"
#include "../third_party/concurrentqueue/blockingconcurrentqueue.h"

// Single thread dedicated to inference (sole owner of the GPU/the backend),
// lock-free MPSC queue (moodycamel::BlockingConcurrentQueue) shared by the
// worker threads of the process.
//
// Backend-agnostic: doesn't depend on LibTorch. The link to the real neural
// network happens via IModelBackend (see libtorch_backend.hpp, compiled
// only if WITH_LIBTORCH is enabled in the build).
class InferenceEngine {
public:
    // max_batch: maximum size of a GPU batch.
    // flush_us: batch accumulation window in microseconds.
    InferenceEngine(std::unique_ptr<IModelBackend> backend, int max_batch, int flush_us);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    void start();
    // PRECONDITION: every worker thread that might still call
    // submit_async/submit_and_wait on this engine must already be done
    // (joined) BEFORE calling stop() — currently true in main.cpp
    // (run_explore/run_arena always th.join() the whole worker pool before
    // engine->stop()), but not enforced by this class. If this precondition
    // is violated by a future refactor (e.g. stop() called while a worker is
    // mid-submit_and_wait), run_loop() drains the remaining queue before
    // exiting (see the .cpp) to cover the narrow window between the last
    // check of running_ and the thread exiting — but a submit_async() called
    // AFTER stop() has already returned (thread_.join() completed) has no
    // one left to drain it: submit_and_wait would block forever on that
    // request.
    void stop();

    // Enqueues the request WITHOUT waiting — used to submit
    // several requests "in flight" at once (so InferenceEngine can group
    // them in the same batching window) and wait for them individually
    // afterwards with wait_ready(req) (see inference_types.hpp).
    // See the shutdown-order precondition documented on stop().
    void submit_async(InferenceRequest* req);

    // BLOCKING call from the worker thread: enqueues the request and waits
    // for the result via wait_ready() — an acquire load on req->ready as a
    // fast path, then a condition_variable wait under req->m, so a real
    // block with no busy-wait (see inference_types.hpp). The caller owns *req
    // for the whole duration of the call.
    void submit_and_wait(InferenceRequest* req);

    // Waits for the result of a request already submitted (submit_async).
    // If no batch at all is answered for the stall timeout while this request
    // waits, the engine is stuck: it prints what it knows (requests submitted and
    // answered, the queue, the last batch) and calls the stall handler, by
    // default abort(), so the conductor retries the phase instead of the run
    // hanging. Only waits that really blocked count, so pausing the whole
    // process (SIGSTOP) is not mistaken for a stall. PLAZ_INFER_STALL_S sets
    // the timeout (600 s; 0 waits forever).
    void wait(InferenceRequest* req);
    // Tests: a shorter timeout and wait step, and a handler instead of abort().
    void set_stall_limits(int timeout_s, int step_ms) {
        stall_timeout_s_ = timeout_s;
        stall_step_ms_ = step_ms;
    }
    void set_stall_handler(std::function<void(const std::string&)> handler) { on_stall_ = std::move(handler); }

    // Name used in this engine's log lines ("net" by default; the arena calls
    // its two engines A and B).
    void set_label(std::string label) { label_ = std::move(label); }

    // Network outputs that were not finite numbers, replaced before they reach
    // the search (see postprocess_and_write). Reported by stop().
    long long nonfinite_values() const { return stats_.nonfinite_values.load(); }
    long long nonfinite_policies() const { return stats_.nonfinite_policies.load(); }

private:
    void run_loop();
    void stall(InferenceRequest* req, int waited_s);
    // Returns 0, or bit 1 if the value was not finite (written as 0) and bit 2
    // if the policy was not (written as uniform over the legal moves).
    // promo_logits: the position's promotion head, nullptr for a network
    // without it.
    static int postprocess_and_write(InferenceRequest* req, const float* from_logits,
                                      const float* delta_logits, float raw_value, const float* promo_logits);
    // Counts a batch with non-finite outputs and, for the first few, prints
    // what was wrong and whether the same input gives it again. promo:
    // nullptr for a network without the promotion head.
    void record_nonfinite(int n, int bad_values, int bad_policies, const std::vector<float>& feat,
                          const std::vector<float>& from, const std::vector<float>& delta,
                          const std::vector<float>& values, const std::vector<float>* promo);

    moodycamel::BlockingConcurrentQueue<InferenceRequest*> queue_;
    std::unique_ptr<IModelBackend> backend_;
    int max_batch_;
    int flush_us_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::string label_ = "net";

    // Stall detection (see wait()).
    int stall_timeout_s_ = 600;
    int stall_step_ms_ = 10000;
    std::function<void(const std::string&)> on_stall_;
    std::atomic<long long> submitted_{0}, answered_{0};
    std::atomic<long long> last_batch_ns_{0};  // steady_clock time at the end of the last batch

    // Where the inference thread spends its time, printed by stop() when the
    // environment variable PLAZ_INFER_STATS is set. Diagnostic only: one
    // relaxed add per phase per batch.
    struct PhaseStats {
        std::atomic<long long> wait_ns{0}, gather_ns{0}, copy_ns{0}, forward_ns{0}, post_ns{0};
        std::atomic<long long> batches{0}, requests{0};
        // Always counted, printed by stop() when non-zero.
        std::atomic<long long> nonfinite_values{0}, nonfinite_policies{0}, nonfinite_batches{0};
    };
    PhaseStats stats_;
};
