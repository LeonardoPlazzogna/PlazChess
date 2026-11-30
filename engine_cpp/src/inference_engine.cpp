#include "inference_engine.hpp"
#include "canonical.hpp"
#include "finite_bits.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "feature_config.hpp"

InferenceEngine::InferenceEngine(std::unique_ptr<IModelBackend> backend, int max_batch, int flush_us)
    : queue_(/*initial capacity hint*/ max_batch * 4),
      backend_(std::move(backend)),
      max_batch_(max_batch),
      flush_us_(flush_us) {
    if (const char* s = std::getenv("PLAZ_INFER_STALL_S")) stall_timeout_s_ = std::atoi(s);
}

InferenceEngine::~InferenceEngine() { stop(); }

void InferenceEngine::start() {
    if (running_.exchange(true)) return;  // already started
    thread_ = std::thread(&InferenceEngine::run_loop, this);
}

void InferenceEngine::stop() {
    if (!running_.exchange(false)) return;  // already stopped
    if (thread_.joinable()) thread_.join();

    if (std::getenv("PLAZ_INFER_STATS")) {
        const long long b = stats_.batches.load(), r = stats_.requests.load();
        auto s = [](const std::atomic<long long>& ns) { return static_cast<double>(ns.load()) * 1e-9; };
        std::fprintf(stderr,
                     "[InferenceEngine] %lld batches, %.1f requests/batch | "
                     "wait %.1fs gather %.1fs copy %.1fs forward %.1fs post %.1fs\n",
                     b, b ? static_cast<double>(r) / static_cast<double>(b) : 0.0, s(stats_.wait_ns),
                     s(stats_.gather_ns), s(stats_.copy_ns), s(stats_.forward_ns), s(stats_.post_ns));
    }

    const long long bad_v = stats_.nonfinite_values.load(), bad_p = stats_.nonfinite_policies.load();
    if (bad_v > 0 || bad_p > 0)
        std::fprintf(stderr,
                     "[InferenceEngine %s] NON-FINITE network outputs: %lld values (used as 0), "
                     "%lld policies (used as uniform), in %lld of %lld batches\n",
                     label_.c_str(), bad_v, bad_p, stats_.nonfinite_batches.load(), stats_.batches.load());
}

void InferenceEngine::submit_async(InferenceRequest* req) {
    req->ready.store(false, std::memory_order_relaxed);
    submitted_.fetch_add(1, std::memory_order_relaxed);
    queue_.enqueue(req);
}

void InferenceEngine::submit_and_wait(InferenceRequest* req) {
    submit_async(req);
    wait(req);
}

void InferenceEngine::wait(InferenceRequest* req) {
    if (stall_timeout_s_ <= 0) {
        wait_ready(req);  // condition_variable wait (see wait_ready in inference_types.hpp)
        return;
    }
    const auto step = std::chrono::milliseconds(stall_step_ms_);
    long long seen = stats_.batches.load(std::memory_order_relaxed);
    long long idle_ms = 0;
    while (!wait_ready_for(req, step)) {
        // Idle time is counted in steps with no batch answered meanwhile, not
        // in elapsed time: a SIGSTOP pause of any length adds one step, and
        // any batch means the inference thread is alive.
        const long long now_b = stats_.batches.load(std::memory_order_relaxed);
        if (now_b != seen) {
            seen = now_b;
            idle_ms = 0;
            continue;
        }
        idle_ms += stall_step_ms_;
        if (idle_ms >= static_cast<long long>(stall_timeout_s_) * 1000) {
            stall(req, static_cast<int>(idle_ms / 1000));
            idle_ms = 0;  // a test handler may let it wait again
        }
    }
}

void InferenceEngine::stall(InferenceRequest* req, int waited_s) {
    const long long last = last_batch_ns_.load(std::memory_order_relaxed);
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[InferenceEngine %s] STALL: a request waited %d s with no batch answered; submitted %lld, "
                  "answered %lld, in the queue about %zu, batches %lld, last batch %s, inference loop %s, "
                  "non-finite batches %lld; this request: ready %d, legal moves %d",
                  label_.c_str(), waited_s, submitted_.load(), answered_.load(), queue_.size_approx(),
                  stats_.batches.load(),
                  last == 0 ? "never" : (std::to_string((now - last) / 1000000000LL) + " s ago").c_str(),
                  running_.load() ? "running" : "stopped", stats_.nonfinite_batches.load(),
                  req->ready.load() ? 1 : 0, req->n_legal);
    if (on_stall_) {
        on_stall_(buf);
        return;
    }
    std::fprintf(stderr, "%s; aborting so the phase is retried\n", buf);
    std::fflush(stderr);
    std::abort();
}

void InferenceEngine::run_loop() {
    std::vector<InferenceRequest*> batch;
    batch.reserve(max_batch_);

    std::vector<float> feat_buf;
    std::vector<float> from_logits_buf, delta_logits_buf, values_buf, promo_logits_buf;

    const auto poll_timeout = std::chrono::microseconds(std::max(1, flush_us_) * 20);
    const auto flush_window = std::chrono::microseconds(std::max(1, flush_us_));

    using Clock = std::chrono::steady_clock;
    auto add_ns = [](std::atomic<long long>& acc, Clock::time_point from, Clock::time_point to) {
        acc.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count(),
                      std::memory_order_relaxed);
    };

    while (running_.load(std::memory_order_relaxed)) {
        batch.clear();
        const auto t_start = Clock::now();

        InferenceRequest* first = nullptr;
        // Blocking wait for the first element, with a timeout so running_ can
        // be rechecked periodically (otherwise stop() would block
        // indefinitely if the queue stays empty).
        if (!queue_.wait_dequeue_timed(first, poll_timeout)) continue;
        batch.push_back(first);
        const auto t_first = Clock::now();

        // Short window to accumulate other requests already in the queue.
        auto deadline = std::chrono::steady_clock::now() + flush_window;
        while (static_cast<int>(batch.size()) < max_batch_) {
            InferenceRequest* r = nullptr;
            if (queue_.try_dequeue(r)) {
                batch.push_back(r);
            } else if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }

        const auto t_gathered = Clock::now();
        const int n = static_cast<int>(batch.size());
        feat_buf.resize(static_cast<size_t>(n) * feature::FEATURE_SIZE);
        for (int i = 0; i < n; i++)
            std::memcpy(&feat_buf[static_cast<size_t>(i) * feature::FEATURE_SIZE], batch[i]->features, feature::FEATURE_SIZE * sizeof(float));

        from_logits_buf.resize(static_cast<size_t>(n) * 64);
        delta_logits_buf.resize(static_cast<size_t>(n) * 64 * 64);
        values_buf.resize(n);
        promo_logits_buf.resize(static_cast<size_t>(n) * PROMO_HEAD_SIZE);
        const auto t_copied = Clock::now();

        const bool has_promo = backend_->forward_with_promo(feat_buf.data(), n, from_logits_buf.data(),
                                                            delta_logits_buf.data(), values_buf.data(),
                                                            promo_logits_buf.data());
        const auto t_forwarded = Clock::now();
        // The moves-left head, when the backend gives it (UCI engine)
        const float* moves_left = backend_->last_moves_left();

        int bad_values = 0, bad_policies = 0;
        for (int i = 0; i < n; i++) {
            batch[i]->out_moves_left = moves_left != nullptr ? moves_left[i] : -1.0f;
            const int bad = postprocess_and_write(batch[i], &from_logits_buf[static_cast<size_t>(i) * 64],
                                                  &delta_logits_buf[static_cast<size_t>(i) * 64 * 64], values_buf[i],
                                                  has_promo ? &promo_logits_buf[static_cast<size_t>(i) * PROMO_HEAD_SIZE]
                                                            : nullptr);
            bad_values += bad & 1;
            bad_policies += (bad >> 1) & 1;
            mark_ready(batch[i]);  // store(true)+notify under lock (see inference_types.hpp)
        }
        answered_.fetch_add(n, std::memory_order_relaxed);
        if (bad_values > 0 || bad_policies > 0)
            record_nonfinite(n, bad_values, bad_policies, feat_buf, from_logits_buf, delta_logits_buf, values_buf,
                             has_promo ? &promo_logits_buf : nullptr);
        const auto t_done = Clock::now();

        add_ns(stats_.wait_ns, t_start, t_first);
        add_ns(stats_.gather_ns, t_first, t_gathered);
        add_ns(stats_.copy_ns, t_gathered, t_copied);
        add_ns(stats_.forward_ns, t_copied, t_forwarded);
        add_ns(stats_.post_ns, t_forwarded, t_done);
        stats_.batches.fetch_add(1, std::memory_order_relaxed);
        stats_.requests.fetch_add(n, std::memory_order_relaxed);
        last_batch_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(t_done.time_since_epoch()).count(),
                             std::memory_order_relaxed);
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
        answered_.fetch_add(1, std::memory_order_relaxed);
    }
}

void InferenceEngine::record_nonfinite(int n, int bad_values, int bad_policies, const std::vector<float>& feat,
                                       const std::vector<float>& from, const std::vector<float>& delta,
                                       const std::vector<float>& values, const std::vector<float>* promo) {
    stats_.nonfinite_values.fetch_add(bad_values, std::memory_order_relaxed);
    stats_.nonfinite_policies.fetch_add(bad_policies, std::memory_order_relaxed);
    if (stats_.nonfinite_batches.fetch_add(1, std::memory_order_relaxed) >= 5) return;  // details for the first 5

    auto count_bad = [](const float* p, size_t len) {
        int c = 0;
        for (size_t i = 0; i < len; i++) c += !finite_bits(p[i]);
        return c;
    };
    const int raw_v = count_bad(values.data(), static_cast<size_t>(n));
    const int raw_f = count_bad(from.data(), static_cast<size_t>(n) * 64);
    const int raw_d = count_bad(delta.data(), static_cast<size_t>(n) * 64 * 64);
    const int raw_p = promo ? count_bad(promo->data(), static_cast<size_t>(n) * PROMO_HEAD_SIZE) : 0;
    int row = -1;
    for (int i = 0; i < n && row < 0; i++)
        if (!finite_bits(values[i]) || count_bad(&from[static_cast<size_t>(i) * 64], 64) > 0 ||
            count_bad(&delta[static_cast<size_t>(i) * 64 * 64], 64 * 64) > 0 ||
            (promo && count_bad(&(*promo)[static_cast<size_t>(i) * PROMO_HEAD_SIZE], PROMO_HEAD_SIZE) > 0))
            row = i;

    // The same inputs again, as the same batch and the first bad row alone: a
    // property of the input and the network repeats both times, one of the
    // batch or the kernel chosen for its size may not.
    std::vector<float> f2(static_cast<size_t>(n) * 64), d2(static_cast<size_t>(n) * 64 * 64), v2(n),
        p2(static_cast<size_t>(n) * PROMO_HEAD_SIZE);
    const bool has_p = backend_->forward_with_promo(feat.data(), n, f2.data(), d2.data(), v2.data(), p2.data());
    const int again = count_bad(v2.data(), v2.size()) + count_bad(f2.data(), f2.size()) + count_bad(d2.data(), d2.size()) +
                      (has_p ? count_bad(p2.data(), p2.size()) : 0);
    std::string alone = "no row with a non-finite raw output";
    if (row >= 0) {
        const bool has_p1 = backend_->forward_with_promo(&feat[static_cast<size_t>(row) * feature::FEATURE_SIZE], 1,
                                                         f2.data(), d2.data(), v2.data(), p2.data());
        const int bad1 = count_bad(v2.data(), 1) + count_bad(f2.data(), 64) + count_bad(d2.data(), 64 * 64) +
                         (has_p1 ? count_bad(p2.data(), PROMO_HEAD_SIZE) : 0);
        alone = "row " + std::to_string(row) + " alone: " + std::to_string(bad1) + " non-finite (value " +
                std::to_string(v2[0]) + ")";
    }
    const std::string raw_promo = promo ? " promotion " + std::to_string(raw_p) : "";
    std::fprintf(stderr,
                 "[InferenceEngine %s] non-finite outputs in a batch of %d: %d values, %d policies; raw entries "
                 "values %d from %d delta %d%s; same batch again: %d non-finite; %s\n",
                 label_.c_str(), n, bad_values, bad_policies, raw_v, raw_f, raw_d, raw_promo.c_str(), again,
                 alone.c_str());
}

// Combines from_logits and delta_logits into the TRUE factorized distribution
// p(from)*p(to|from), via two separate log_softmax passes (one over the 64
// from-squares, one per row over the 64 to-squares) — then restricted and
// renormalized over the subset of legal moves. train.py trains the network
// on exactly this: separate log_softmax(from_logits) and
// log_softmax(delta_logits, dim=row).
//
// With --underpromotion the four pieces of a promotion share the probability
// of its (from, to) cell: times p(piece | promotion), the softmax over the 4
// pieces of the network's promotion head (see IModelBackend::
// forward_with_promo). A network without the head keeps the whole cell on
// the queen, the other pieces getting the floor of 1e-12.
int InferenceEngine::postprocess_and_write(InferenceRequest* req, const float* from_logits,
                                            const float* delta_logits, float raw_value, const float* promo_logits) {
    // Non-finite outputs: a NaN value from the network (fp16) would reach the
    // backups and the transposition table, which keeps it for every later
    // visit of that position in the thread, and a node whose children all
    // have W = NaN has none to choose. A value that is not a finite number is
    // used as 0 and counted (see stop()), and a policy whose logits are not
    // all finite gets uniform priors, also counted. The tests read the
    // exponent bits: under -ffast-math std::isfinite is folded to true (see
    // finite_bits.hpp).
    int bad = 0;
    if (!finite_bits(raw_value)) {
        raw_value = 0.0f;
        bad |= 1;
    }
    // Value convention: the Z target is RELATIVE TO THE SIDE TO MOVE (+1 if
    // the mover went on to win), so the network produces "value for the side
    // to move". The conversion to root_perspective is therefore:
    //   +raw if the side to move matches root_perspective, -raw otherwise.
    // stm of the side to move: canonical_flip==true <=> Black to move <=> -1.
    int stm = req->canonical_flip ? -1 : +1;
    req->out_value = (stm == req->perspective) ? raw_value : -raw_value;

    const int n = req->n_legal;
    if (n <= 0) return bad;  // "value only" request (evaluate_many / LEAF_NEEDS_EVAL)

    bool logits_finite = all_finite_bits(from_logits, 64);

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
        int i = squares_of(idx) / 64, j = squares_of(idx) % 64;

        if (!row_done[i]) {
            const float* row = delta_logits + static_cast<size_t>(i) * 64;
            logits_finite &= all_finite_bits(row, 64);
            float row_max = *std::max_element(row, row + 64);
            float row_sum = 0.0f;
            for (int c = 0; c < 64; c++) row_sum += std::exp(row[c] - row_max);
            log_row_norm[i] = row_max + std::log(std::max(row_sum, 1e-30f));
            row_done[i] = true;
        }

        float log_p_delta_ij = delta_logits[static_cast<size_t>(i) * 64 + j] - log_row_norm[i];
        combined[k] = log_p_from[i] + log_p_delta_ij;

        if ((req->promotion_bits[k >> 6] >> (k & 63)) & 1) {
            const int piece = promo_of(idx);
            if (promo_logits != nullptr) {
                // canonical frame: rank 7 -> rank 8, files as they are
                const int file = i % 8, dir = j % 8 - file + 1;
                const float* row = promo_logits + (file * 3 + dir) * 4;
                logits_finite &= all_finite_bits(row, 4);
                const float row_max = std::max(std::max(row[0], row[1]), std::max(row[2], row[3]));
                float row_sum = 0.0f;
                for (int c = 0; c < 4; c++) row_sum += std::exp(row[c] - row_max);
                combined[k] += row[piece] - row_max - std::log(std::max(row_sum, 1e-30f));
            } else if (piece != PROMO_QUEEN) {
                combined[k] -= 1e4f;  // exp() below underflows to 0 (not -inf: -ffast-math)
            }
        }
    }

    float m = *std::max_element(combined.begin(), combined.begin() + n);
    float z = 0.0f;
    for (int k = 0; k < n; k++) {
        combined[k] = std::exp(combined[k] - m);
        z += combined[k];
    }
    const bool policy_ok = logits_finite && z > 0.0f && finite_bits(z);
    for (int k = 0; k < n; k++)
        req->out_probs[k] = policy_ok ? std::max(combined[k] / z, 1e-12f) : (1.0f / n);
    return policy_ok ? bad : (bad | 2);
}
