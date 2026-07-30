#!/usr/bin/env bash
# =============================================================================
# run_validation.sh — build + parity check + NPS benchmark (comparing
# before/after the freeze+optimize_for_inference inference optimization) +
# smoke test of the anchored evaluation (evaluate_anchors.py).
#
# Run this on the training machine (RTX 4090, Linux, CUDA 13, LibTorch).
# Saves everything to a timestamped report.
#
# USAGE:
#   export LIBTORCH=/path/to/libtorch         # LibTorch cu130, same version as PyTorch
#   ./run_validation.sh                       # or:  LIBTORCH=/... ./run_validation.sh
#
# Optional:
#   DEVICE=cuda            (default cuda; use 'cpu' for a test without a GPU)
#   WEIGHTS=test_model_jit.pt   (jit to benchmark; default = test model)
#   JOBS=$(nproc)          (build parallelism)
#   ANCHOR_GAMES=20        (games for the anchor eval smoke test; 0 = skip)
#   ANCHOR_SIMS=80         (n_simulations for the anchor eval smoke test)
#   SYZYGY_PATH=/path/tb   (if set: tests probe + DTZ rescoring; requires
#                           vendored Fathom and the tables. Empty = skip)
#   SYZYGY_TEST_GAMES=200  (games for the end-to-end explore with rescoring)
# =============================================================================
set -u

# --- Auto-detect the project root (this script's directory) ------------------
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$PROJ/engine_cpp"
DEVICE="${DEVICE:-cuda}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"   # RTX 4090 (Ada)

TS="$(date +%Y%m%d_%H%M%S)"
REPORT="$PROJ/run_validation_report_$TS.txt"

log(){ echo "$@" | tee -a "$REPORT"; }
hr(){ log ""; log "================================================================"; log "$1"; log "================================================================"; }

# --- Preliminary checks -------------------------------------------------------
: > "$REPORT"
hr "run_validation — $TS"
log "PROJ    = $PROJ"
log "ENGINE  = $ENGINE"
log "DEVICE  = $DEVICE   JOBS = $JOBS   TORCH_CUDA_ARCH_LIST = $TORCH_CUDA_ARCH_LIST"

if [ -z "${LIBTORCH:-}" ]; then
    log "ERROR: LIBTORCH variable not set. Run:  export LIBTORCH=/path/to/libtorch"
    exit 1
fi
if [ ! -d "$LIBTORCH" ]; then
    log "ERROR: LIBTORCH='$LIBTORCH' is not a directory."
    exit 1
fi
log "LIBTORCH= $LIBTORCH"
command -v cmake >/dev/null || { log "ERROR: cmake not found in PATH."; exit 1; }
command -v python3 >/dev/null || { log "ERROR: python3 not found in PATH."; exit 1; }
cd "$ENGINE" || { log "ERROR: engine_cpp folder not found."; exit 1; }

# --- Build function (arg1 = build dir, arg2 = optimization ON/OFF) -----------
build_variant(){
    local dir="$1" opt="$2"
    hr "BUILD ($dir, WITH_INFER_OPT=$opt)"
    rm -rf "$dir"
    if cmake -B "$dir" -DWITH_LIBTORCH=ON -DWITH_INFER_OPT="$opt" \
             -DCMAKE_PREFIX_PATH="$LIBTORCH" -DCMAKE_BUILD_TYPE=Release >>"$REPORT" 2>&1 \
       && cmake --build "$dir" -j"$JOBS" >>"$REPORT" 2>&1; then
        log "  BUILD OK ($dir)"
        return 0
    else
        log "  BUILD FAILED ($dir) — see the log above in the report."
        return 1
    fi
}

# =============================================================================
# 1. BUILD: optimized variant (build/) and non-optimized variant (build_noopt/)
# =============================================================================
build_variant "build"       "ON"  || exit 1
build_variant "build_noopt" "OFF" || log "  (continuing without the baseline comparison)"

# =============================================================================
# 2. PARITY CHECK (optimized build, fp32 on CPU for determinism)
# =============================================================================
hr "PARITY CHECK (freeze+optimize vs Python reference)"
log "--- 2a. Python reference (NON-optimized network) ---"
python3 "$ENGINE/tools/gen_parity_check_model.py" 2>&1 | tee -a "$REPORT"
if [ -f test_model_jit.pt ] && [ -f test_input.bin ]; then
    log ""
    log "--- 2b. C++/LibTorch output (network WITH freeze+optimize, fp32/CPU) ---"
    ./build/parity_check_libtorch test_model_jit.pt test_input.bin cpu 2>&1 | tee -a "$REPORT"
    log ""
    log ">>> MANUALLY COMPARE 2a vs 2b: they should match within ~1e-4/1e-5."
    log ">>> Small differences = OK (conv-BN fusion). Large ones = a problem."
else
    log "  ERROR: gen_parity_check_model.py did not produce the test files — skipping parity."
fi

# =============================================================================
# 3. NPS BENCHMARK: network throughput on GPU (fp16), with and without optim.
# =============================================================================
WEIGHTS="${WEIGHTS:-test_model_jit.pt}"
run_bench(){  # arg1 = bench executable, arg2 = label, arg3 = output file
    local exe="$1" label="$2" out="$3"
    if [ -x "$exe" ] && [ -f "$WEIGHTS" ]; then
        log ""
        log "--- NPS ($label) ---"
        "$exe" gpu --weights-jit "$WEIGHTS" --device "$DEVICE" --fp16 true 2>&1 | tee "$out" | tee -a "$REPORT"
    else
        log "  [skip] $label: missing executable ($exe) or weights ($WEIGHTS)."
        return 1
    fi
}
hr "NPS BENCHMARK (bench gpu)"
run_bench "./build/bench"       "OPTIMIZED (freeze+optimize)" /tmp/nps_opt.txt
run_bench "./build_noopt/bench" "BASELINE (no optimization)"  /tmp/nps_base.txt

# =============================================================================
# 4. SUMMARY: % gain at key batch sizes (pos/s = 3rd column of the bench table)
# =============================================================================
hr "SUMMARY — NPS gain (optimized vs baseline)"
get_nps(){ awk -v b="$1" '$1==b {print $3}' "$2" 2>/dev/null | head -1; }
if [ -f /tmp/nps_opt.txt ] && [ -f /tmp/nps_base.txt ]; then
    printf "  %-8s %-14s %-14s %-10s\n" "batch" "baseline" "optimized" "gain" | tee -a "$REPORT"
    for b in 8 32 128 256; do
        o="$(get_nps "$b" /tmp/nps_opt.txt)"; s="$(get_nps "$b" /tmp/nps_base.txt)"
        if [ -n "$o" ] && [ -n "$s" ] && [ "$s" != "0" ]; then
            g="$(awk -v o="$o" -v s="$s" 'BEGIN{printf "%+.1f%%", (o-s)/s*100}')"
            printf "  %-8s %-14s %-14s %-10s\n" "$b" "$s" "$o" "$g" | tee -a "$REPORT"
        fi
    done
else
    log "  Comparison not available (one of the two builds or benches is missing)."
    log "  The optimized build's NPS is still in /tmp/nps_opt.txt and in the report."
fi

# =============================================================================
# 5. ANCHOR EVAL — end-to-end smoke test of the anchored evaluation on GPU.
#
# Uses the test model (test_model_jit.pt, 105 planes, generated in step 2)
# as the CANDIDATE (libtorch) and has it play against the heuristic-cycle-1
# anchor. Validates on REAL HARDWARE the chain that can't be tested in
# development:
#   - C++ arena with PER-SIDE backend (libtorch candidate vs heuristic anchor);
#   - GPU loading of the jit as side A of the arena;
#   - ELO computation + evaluate_anchors.py output.
# It does NOT measure strength (the test model is randomly initialized): what
# matters is that the pipeline runs and produces a number. Skip with
# ANCHOR_GAMES=0.
# =============================================================================
hr "ANCHOR EVAL (evaluate_anchors.py — smoke test)"
ANCHOR_GAMES="${ANCHOR_GAMES:-20}"
ANCHOR_SIMS="${ANCHOR_SIMS:-80}"
CAND="$ENGINE/test_model_jit.pt"
if [ "$ANCHOR_GAMES" = "0" ]; then
    log "  [skip] ANCHOR_GAMES=0."
elif [ -x "$ENGINE/build/selfplay_engine" ] && [ -f "$CAND" ]; then
    log "  candidate = $CAND (test model, random)"
    log "  anchor    = heuristic-cycle-1 (ELO 0)   games=$ANCHOR_GAMES sims=$ANCHOR_SIMS device=$DEVICE"
    log ""
    # Runs in a temporary dir: the artifacts (match JSON) stay contained
    # there and get removed; --no-csv avoids polluting the run CSV.
    ANCHOR_WORK="$(mktemp -d)"
    ( cd "$ANCHOR_WORK" && \
      python3 "$PROJ/evaluate_anchors.py" --candidate "$CAND" --cycle 0 \
              --n-games "$ANCHOR_GAMES" --sims "$ANCHOR_SIMS" \
              --device "$DEVICE" --fp16 true --no-csv ) 2>&1 | tee -a "$REPORT"
    rc=${PIPESTATUS[0]}
    rm -rf "$ANCHOR_WORK"
    log ""
    if [ "$rc" = "0" ]; then
        log ">>> If a line 'anchored ELO ~ N [lo..hi]' appears above -> anchor eval pipeline OK."
        log ">>> The value is noisy (random model): what matters is that it RUNS, not the strength."
    else
        log ">>> ERROR: evaluate_anchors.py exited with code $rc — see the output above."
    fi
else
    log "  [skip] anchor eval: missing $ENGINE/build/selfplay_engine or $CAND"
    log "         (step 2 must have generated test_model_jit.pt, and step 1 the build)."
fi

# =============================================================================
# 6. SYZYGY — real probe (WDL adjudication) + DTZ rescoring. Only if
#    SYZYGY_PATH is set and Fathom is vendored. Uses a dedicated build_syzygy/
#    (WITH_SYZYGY=ON, without LibTorch: faster, heuristic backend is enough).
#    Validates what in development was only structural: the Fathom binding
#    COMPILES, the tables load, and the WDL/DTZ probes + optimal_policy give
#    the expected results on known endgames.
# =============================================================================
hr "SYZYGY (tablebases: WDL probe + DTZ rescoring)"
if [ -z "${SYZYGY_PATH:-}" ]; then
    log "  [skip] SYZYGY_PATH not set (export SYZYGY_PATH=/path/tables to test)."
elif [ ! -f "$ENGINE/third_party/fathom/tbprobe.c" ]; then
    log "  [skip] Fathom not vendored — run: ./engine_cpp/third_party/fathom/fetch_fathom.sh"
elif [ ! -d "$SYZYGY_PATH" ]; then
    log "  [skip] SYZYGY_PATH='$SYZYGY_PATH' is not a directory."
else
    log "  SYZYGY_PATH = $SYZYGY_PATH"
    hr "BUILD (build_syzygy, WITH_SYZYGY=ON)"
    rm -rf build_syzygy
    if cmake -B build_syzygy -DWITH_SYZYGY=ON -DCMAKE_BUILD_TYPE=Release >>"$REPORT" 2>&1 \
       && cmake --build build_syzygy -j"$JOBS" >>"$REPORT" 2>&1; then
        log "  BUILD OK (build_syzygy) — the Fathom binding compiles on the target."

        # 6a. Direct probe of known endgames (deterministic, no game needed).
        log ""
        log "--- 6a. Direct probe (KQvK/KRvK won, KNvK draw) ---"
        if ./build_syzygy/syzygy_probe "$SYZYGY_PATH" 2>&1 | tee -a "$REPORT"; then
            log "  PROBE OK: tables loaded, WDL/DTZ/optimal_policy correct on known endgames."
        else
            log "  PROBE FAILED — see above (missing tables? WDL only, no DTZ?)."
        fi

        # 6b. End-to-end explore with rescoring (heuristic: no GPU needed).
        log ""
        log "--- 6b. Explore + DTZ rescoring (heuristic backend) ---"
        SZ_GAMES="${SYZYGY_TEST_GAMES:-200}"
        rm -rf /tmp/sz_explore && mkdir -p /tmp/sz_explore
        ./build_syzygy/selfplay_engine --mode explore --backend heuristic --cycle 1 \
            --n-games "$SZ_GAMES" --n-threads "$JOBS" --n-simulations 120 \
            --out-dir /tmp/sz_explore \
            --syzygy-path "$SYZYGY_PATH" --syzygy-rescore true --syzygy-rescore-plies 8 \
            2>&1 | tee -a "$REPORT"
        rm -rf /tmp/sz_explore
        log ""
        log ">>> In the EXPLORE summary, 'tablebase=N' with N>0 = adjudication+rescoring active."
        log ">>> If N=0 it's only because few games reach the endgame: raise SYZYGY_TEST_GAMES."
        log ">>> The deterministic probe in 6a is the solid proof that the DTZ chain works."
    else
        log "  BUILD FAILED (build_syzygy) — see the log in the report (Fathom present? C toolchain?)."
    fi
fi

hr "DONE — full report saved to:"
log "  $REPORT"
