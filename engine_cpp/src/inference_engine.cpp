#include "inference_engine.hpp"
#include "canonical.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
#include "feature_config.hpp"

InferenceEngine::InferenceEngine(std::unique_ptr<IModelBackend> backend, int max_batch, int flush_us)
    : queue_(/*initial capacity hint*/ max_batch * 4),
      backend_(std::move(backend)),
      max_batch_(max_batch),
      flush_us_(flush_us) {}

InferenceEngine::~InferenceEngine() { stop(); }

void InferenceEngine::start() {
    if (running_.exchange(true)) return;  // already started
    thread_ = std::thread(&InferenceEngine::run_loop, this);
}

void InferenceEngine::stop() {
    if (!running_.exchange(false)) return;  // already stopped
    if (thread_.joinable()) thread_.join();
}

void InferenceEngine::submit_async(InferenceRequest* req) {
    req->ready.store(false, std::memory_order_relaxed);
    queue_.enqueue(req);
}

void InferenceEngine::submit_and_wait(InferenceRequest* req) {
    submit_async(req);
    wait_ready(req);  // condition_variable wait (see wait_ready in inference_types.hpp)
}

void InferenceEngine::run_loop() {
    std::vector<InferenceRequest*> batch;
    batch.reserve(max_batch_);

    std::vector<float> feat_buf;
    std::vector<float> from_logits_buf, delta_logits_buf, values_buf;

    const auto poll_timeout = std::chrono::microseconds(std::max(1, flush_us_) * 20);
    const auto flush_window = std::chrono::microseconds(std::max(1, flush_us_));

    while (running_.load(std::memory_order_relaxed)) {
        batch.clear();

        InferenceRequest* first = nullptr;
        // Blocking wait for the first element, with a timeout so running_ can
        // be rechecked periodically (otherwise stop() would block
        // indefinitely if the queue stays empty).
        if (!queue_.wait_dequeue_timed(first, poll_timeout)) continue;
        batch.push_back(first);

        // Short window to accumulate other requests already in the queue
        // (equivalent to the batch-accumulation loop in
        // _inference_server_proc in the prototype).
        auto deadline = std::chrono::steady_clock::now() + flush_window;
        while (static_cast<int>(batch.size()) < max_batch_) {
            InferenceRequest* r = nullptr;
            if (queue_.try_dequeue(r)) {
                batch.push_back(r);
            } else if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }

        const int n = static_cast<int>(batch.size());
        feat_buf.resize(static_cast<size_t>(n) * feature::FEATURE_SIZE);
        for (int i = 0; i < n; i++)
            std::memcpy(&feat_buf[static_cast<size_t>(i) * feature::FEATURE_SIZE], batch[i]->features, feature::FEATURE_SIZE * sizeof(float));

        from_logits_buf.resize(static_cast<size_t>(n) * 64);
        delta_logits_buf.resize(static_cast<size_t>(n) * 64 * 64);
        values_buf.resize(n);

        backend_->forward(feat_buf.data(), n, from_logits_buf.data(), delta_logits_buf.data(), values_buf.data());

        for (int i = 0; i < n; i++) {
            postprocess_and_write(batch[i], &from_logits_buf[static_cast<size_t>(i) * 64],
                                   &delta_logits_buf[static_cast<size_t>(i) * 64 * 64], values_buf[i]);
            mark_ready(batch[i]);  // store(true)+notify under lock (see inference_types.hpp)
        }
    }

    // Final drain: covers the narrow window between the last check of
    // running_ and this thread exiting, during which a submit_async() from
    // another thread might have already enqueued a request that would
    // otherwise never be processed — leaving the caller blocked forever in
    // submit_and_wait (see the note on stop() in inference_engine.hpp).
    // Doesn't cover a submit_async() that happens after stop() returns (no
    // thread remains to drain it): that stays the caller's responsibility,
    // who must follow the documented shutdown order.
    InferenceRequest* leftover = nullptr;
    while (queue_.try_dequeue(leftover)) {
        leftover->out_value = 0.0f;
        if (leftover->n_legal > 0) {
            float uniform = 1.0f / static_cast<float>(leftover->n_legal);
            for (int i = 0; i < leftover->n_legal; i++) leftover->out_probs[i] = uniform;
        }
        mark_ready(leftover);
    }
}

// Combines from_logits and delta_logits into the TRUE factorized distribution
// p(from)*p(to|from), via two separate log_softmax passes (one over the 64
// from-squares, one per row over the 64 to-squares) — then restricted and
// renormalized over the subset of legal moves.
//
// NOTE: this FIXES a bug identified in the existing Python adapter
// (the prototype's policy()/policy_arrays()/policy_value_arrays()), which summed
// the raw logits `from_logits + delta_logits` without the per-row
// normalization term (logsumexp(delta_logits[i,:])), introducing a systematic
// bias between moves with different from-squares. train.py trains the
// network assuming exactly this: separate log_softmax(from_logits) and
// log_softmax(delta_logits, dim=row) — the same thing done here.
void InferenceEngine::postprocess_and_write(InferenceRequest* req, const float* from_logits,
                                             const float* delta_logits, float raw_value) {
    // FIXED BUG (value convention): the Z target is RELATIVE TO THE SIDE TO
    // MOVE (+1 if the mover went on to win), so the network produces "value
    // for the side to move". The conversion to root_perspective is therefore:
    //   +raw if the side to move matches root_perspective, -raw otherwise.
    // Previously sign(perspective) was used (a "relative to White"
    // interpretation), correct ONLY with White to move and with the wrong
    // sign with Black to move.
    // stm of the side to move: canonical_flip==true <=> Black to move <=> -1.
    int stm = req->canonical_flip ? -1 : +1;
    req->out_value = (stm == req->perspective) ? raw_value : -raw_value;

    const int n = req->n_legal;
    if (n <= 0) return;  // "value only" request (evaluate_many / LEAF_NEEDS_EVAL)

    // log_softmax(from_logits) over 64 elements
    std::array<float, 64> log_p_from;
    float from_max = *std::max_element(from_logits, from_logits + 64);
    float from_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        log_p_from[i] = from_logits[i] - from_max;
        from_sum += std::exp(log_p_from[i]);
    }
    float log_from_norm = std::log(std::max(from_sum, 1e-30f));
    for (int i = 0; i < 64; i++) log_p_from[i] -= log_from_norm;

    // Per-row log_softmax of delta_logits [64,64] — computed only for the
    // from-squares actually present among the legal moves (avoids
    // normalizing 64 rows when only a few are needed).
    std::array<float, 64> log_row_norm{};
    std::array<bool, 64> row_done{};
    row_done.fill(false);

    std::array<float, 256> combined;
    for (int k = 0; k < n; k++) {
        // legal_from_to[k] is in ABSOLUTE coordinates; the network is
        // evaluated on canonicalized features, so to read the right policy
        // cell the index is converted to the canonical frame (identity if
        // White is to move). out_probs[k] stays associated with the k-th
        // absolute move.
        uint16_t idx = canonical::canon_move_index(req->legal_from_to[k], req->canonical_flip);
        int i = idx / 64, j = idx % 64;

        if (!row_done[i]) {
            const float* row = delta_logits + static_cast<size_t>(i) * 64;
            float row_max = *std::max_element(row, row + 64);
            float row_sum = 0.0f;
            for (int c = 0; c < 64; c++) row_sum += std::exp(row[c] - row_max);
            log_row_norm[i] = row_max + std::log(std::max(row_sum, 1e-30f));
            row_done[i] = true;
        }

        float log_p_delta_ij = delta_logits[static_cast<size_t>(i) * 64 + j] - log_row_norm[i];
        combined[k] = log_p_from[i] + log_p_delta_ij;
    }

    float m = *std::max_element(combined.begin(), combined.begin() + n);
    float z = 0.0f;
    for (int k = 0; k < n; k++) {
        combined[k] = std::exp(combined[k] - m);
        z += combined[k];
    }
    for (int k = 0; k < n; k++)
        req->out_probs[k] = (z > 0.0f) ? std::max(combined[k] / z, 1e-12f) : (1.0f / n);
}
