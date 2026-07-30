#pragma once
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include "inference_types.hpp"
#include "../third_party/concurrentqueue/blockingconcurrentqueue.h"

// Single thread dedicated to inference (sole owner of the GPU/the backend),
// lock-free MPSC queue (moodycamel::BlockingConcurrentQueue). Replaces
// the Python prototype's central multiprocessing + SharedMemory + Queue server
// (_inference_server_proc) with an in-process/multi-thread design.
//
// Backend-agnostic: doesn't depend on LibTorch. The link to the real neural
// network happens via IModelBackend (see libtorch_backend.hpp, compiled
// only if WITH_LIBTORCH is enabled in the build).
class InferenceEngine {
public:
    // max_batch: maximum size of a GPU batch (equivalent to
    //   CENTRAL_MAX_BATCH in the prototype).
    // flush_us: batch accumulation window in microseconds (equivalent to
    //   CENTRAL_FLUSH_MS, in microseconds here for more precision since the
    //   lack of IPC makes the baseline latency much lower).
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

    // Enqueues the request WITHOUT waiting — used when you want to submit
    // several requests "in flight" at once (so InferenceEngine can group
    // them in the same batching window) and wait for them individually
    // afterwards with wait_ready(req) (see inference_types.hpp).
    // See the shutdown-order precondition documented on stop().
    void submit_async(InferenceRequest* req);

    // BLOCKING call from the worker thread: enqueues the request and waits
    // for the result via wait_ready() — an acquire load on req->ready as a
    // fast path, then a condition_variable wait under req->m, so a real
    // block with no busy-wait (inference_types.hpp documents why
    // std::atomic<bool>::wait was dropped). The caller owns *req for the
    // whole duration of the call.
    void submit_and_wait(InferenceRequest* req);

private:
    void run_loop();
    static void postprocess_and_write(InferenceRequest* req, const float* from_logits,
                                       const float* delta_logits, float raw_value);

    moodycamel::BlockingConcurrentQueue<InferenceRequest*> queue_;
    std::unique_ptr<IModelBackend> backend_;
    int max_batch_;
    int flush_us_;
    std::thread thread_;
    std::atomic<bool> running_{false};
};
