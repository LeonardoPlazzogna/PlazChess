#!/usr/bin/env bash
# =============================================================================
# preflight.sh — validation before a run (steps 1-7), with pass/fail, on Linux
# with an NVIDIA GPU, CUDA and LibTorch. Chains together:
#   1. Build (LibTorch + optional Syzygy + freeze/optimize)
#   2. Engine selfcheck (perft + MCTS + inference + selfplay + syzygy)        [correctness]
#   3. Automatic PARITY CHECK: LibTorch/C++ network == PyTorch
#   4. Syzygy probe (if SYZYGY_PATH)                                          [TB correctness]
#   5. Throughput bench (NPS + games/hour) -> run duration estimate          [sizing]
#   6. Conductor dry-run (a few cycles, isolated folder)                     [end-to-end loop]
#   7. RESUME test (relaunch -> resumes from the right cycle)                [robustness]
#
# USAGE:
#   export LIBTORCH=/path/to/libtorch
#   export SYZYGY_PATH=/path/to/tables       # optional (enables Syzygy steps)
#   ./preflight.sh
#
# Optional: DEVICE=cuda|cpu  JOBS=$(nproc)  PARITY_TOL=1e-2
# Exit 0 if all checks pass, 1 otherwise.
# =============================================================================
set -u

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="$PROJ/engine_cpp"
BUILD="$ENGINE/build"
DEVICE="${DEVICE:-cuda}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
PARITY_TOL="${PARITY_TOL:-1e-2}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

TS="$(date +%Y%m%d_%H%M%S)"
REPORT="$PROJ/preflight_report_$TS.txt"
: > "$REPORT"

PASS=0; FAIL=0
log(){ echo "$@" | tee -a "$REPORT"; }
hr(){ log ""; log "================================================================"; log "$1"; log "================================================================"; }
ok(){ log "  [PASS] $1"; PASS=$((PASS+1)); }
ko(){ log "  [FAIL] $1"; FAIL=$((FAIL+1)); }

hr "PREFLIGHT — $TS"
log "PROJ=$PROJ  DEVICE=$DEVICE  JOBS=$JOBS  PARITY_TOL=$PARITY_TOL"

# --- Prerequisites ------------------------------------------------------------
[ -n "${LIBTORCH:-}" ] || { log "ERROR: LIBTORCH not set (export LIBTORCH=/path/libtorch)."; exit 1; }
[ -d "$LIBTORCH" ] || { log "ERROR: LIBTORCH='$LIBTORCH' is not a directory."; exit 1; }
command -v cmake >/dev/null   || { log "ERROR: cmake not found."; exit 1; }
command -v python3 >/dev/null || { log "ERROR: python3 not found."; exit 1; }

WITH_SZ=OFF
if [ -n "${SYZYGY_PATH:-}" ] && [ -f "$ENGINE/third_party/fathom/tbprobe.c" ]; then
    WITH_SZ=ON
elif [ -n "${SYZYGY_PATH:-}" ]; then
    log "NOTE: SYZYGY_PATH is set but Fathom is not vendored -> Syzygy steps skipped."
    log "      (run ./engine_cpp/third_party/fathom/fetch_fathom.sh)"
fi

# =============================================================================
# 1. BUILD
# =============================================================================
hr "1. BUILD (WITH_LIBTORCH=ON, WITH_SYZYGY=$WITH_SZ, WITH_INFER_OPT=ON)"
if cmake -B "$BUILD" -S "$ENGINE" -DWITH_LIBTORCH=ON -DWITH_SYZYGY=$WITH_SZ -DWITH_INFER_OPT=ON \
         -DCMAKE_PREFIX_PATH="$LIBTORCH" -DCMAKE_BUILD_TYPE=Release >>"$REPORT" 2>&1 \
   && cmake --build "$BUILD" -j"$JOBS" >>"$REPORT" 2>&1; then
    ok "build completed"
else
    ko "build FAILED — see the report; no point continuing."
    hr "PREFLIGHT ABORTED"; exit 1
fi

# =============================================================================
# 2. Engine SELFCHECK (correctness)
# =============================================================================
hr "2. SELFCHECK (engine/MCTS/inference/selfplay correctness)"
run_check(){  # $1 = name, rest = command
    local name="$1"; shift
    local bin="$1"
    if [ ! -x "$bin" ]; then ko "$name (missing binary: $bin)"; return; fi
    local out rc
    out="$("$@" 2>&1)"; rc=$?
    printf '%s\n' "$out" | tail -3 >> "$REPORT"
    # The PRIMARY check is the exit code (rc). The grep is only a safety net
    # for tests that print an error but exit 0: case-SENSITIVE match on
    # unambiguous markers, to avoid catching words from successful output
    # (e.g. "failed=0" = zero failures).
    if [ $rc -eq 0 ] && ! printf '%s\n' "$out" | grep -qE "MISMATCH|Segmentation|core dumped|Assertion"; then
        ok "$name"
    else
        ko "$name (rc=$rc)"; printf '%s\n' "$out" | tail -15 | tee -a "$REPORT"
    fi
}
run_check "perft"                     "$BUILD/perft"
run_check "mcts_selfcheck"            "$BUILD/mcts_selfcheck"
run_check "search_sign_check"         "$BUILD/search_sign_check"
run_check "inference_engine_selfcheck" "$BUILD/inference_engine_selfcheck"
run_check "selfplay_selfcheck"        "$BUILD/selfplay_selfcheck"
run_check "tree_reset_regression"     "$BUILD/tree_reset_regression"
run_check "syzygy_selfcheck"          "$BUILD/syzygy_selfcheck"
run_check "behavior_checks"           "$BUILD/behavior_checks"
run_check "replay buffer (train.py)"  "$(command -v python3)" "$PROJ/tests/test_replay_buffer.py"
run_check "data archive (conductor)"  "$(command -v python3)" "$PROJ/tests/test_data_archive.py"
run_check "durable writes"            "$(command -v python3)" "$PROJ/tests/test_durability.py"
run_check "value subset (train.py)"   "$(command -v python3)" "$PROJ/tests/test_value_fraction.py"
run_check "search value target"       "$(command -v python3)" "$PROJ/tests/test_value_q.py"
run_check "sample cap per game"       "$(command -v python3)" "$PROJ/tests/test_sample_cap.py"
run_check "run seed"                  "$(command -v python3)" "$PROJ/tests/test_base_seed.py"
run_check "anchors per run"           "$(command -v python3)" "$PROJ/tests/test_anchor_dir.py"
run_check "explore search, gate"      "$(command -v python3)" "$PROJ/tests/test_gate_explore_env.py"
run_check "long-run options"          "$(command -v python3)" "$PROJ/tests/test_longrun_options.py"
run_check "Stockfish ladder estimate"  "$(command -v python3)" "$PROJ/tests/test_stockfish_ladder.py"
run_check "engine phase timeout"      "$(command -v python3)" "$PROJ/tests/test_engine_timeout.py"
run_check "value check (conductor)"   "$(command -v python3)" "$PROJ/tests/test_value_check.py"
run_check "resign threshold (conductor)" "$(command -v python3)" "$PROJ/tests/test_resign_threshold.py"
run_check "engine retry (conductor)"  "$(command -v python3)" "$PROJ/tests/test_engine_retry.py"
run_check "EMA and learning rate"     "$(command -v python3)" "$PROJ/tests/test_ema_lr.py"
run_check "sequential arena (conductor)" "$(command -v python3)" "$PROJ/tests/test_arena_sequential.py"

# =============================================================================
# 3. PARITY CHECK (make-or-break): LibTorch/C++ network == PyTorch
# =============================================================================
hr "3. PARITY CHECK (LibTorch/C++ vs PyTorch, fp32/CPU)"
cd "$ENGINE" || { ko "cd engine_cpp"; }
if python3 "$ENGINE/tools/gen_parity_check_model.py" >>"$REPORT" 2>&1 \
   && [ -f test_model_jit.pt ] && [ -f test_input.bin ]; then
    CPP_OUT="$(mktemp)"
    "$BUILD/parity_check_libtorch" test_model_jit.pt test_input.bin cpu >"$CPP_OUT" 2>&1
    cat "$CPP_OUT" >> "$REPORT"
    # Comparator: recomputes the PyTorch reference (torch.jit.load) and
    # compares it against the captured C++ values, within PARITY_TOL.
    if PARITY_TOL="$PARITY_TOL" python3 - "$CPP_OUT" <<'PY'
import os, re, sys
import numpy as np, torch
tol = float(os.environ.get("PARITY_TOL", "1e-2"))
cpp_txt = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
def floats(after_label):
    m = re.search(re.escape(after_label) + r".*?=\s*(.*)", cpp_txt)
    if not m: return None
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", m.group(1))]
c_from = floats("from_logits"); c_delta = floats("delta_logits"); c_val = floats("value")
if not (c_from and c_delta and c_val):
    print("PARITY: could not parse the C++ output"); sys.exit(2)
net = torch.jit.load("test_model_jit.pt").eval()
x = torch.from_numpy(np.fromfile("test_input.bin", dtype=np.float32).reshape(1, -1, 8, 8))
with torch.no_grad():
    fl, dl, v = net(x)
ref = list(fl[0, :5].tolist()) + list(dl[0, 0, :5].tolist()) + [float(v.reshape(-1)[0])]
got = c_from[:5] + c_delta[:5] + c_val[:1]
md = max(abs(a - b) for a, b in zip(ref, got))
print(f"PARITY: max|diff| = {md:.2e}  (tol {tol:.0e})")
sys.exit(0 if md < tol else 1)
PY
    then ok "parity (LibTorch == PyTorch within tolerance)"; else ko "parity OUT OF tolerance or unparsable (make-or-break!)"; fi
    rm -f "$CPP_OUT"
else
    ko "parity: gen_parity_check_model.py did not produce the artifacts"
fi
cd "$PROJ" || true

# =============================================================================
# 4. SYZYGY probe (tablebase correctness, if enabled)
# =============================================================================
hr "4. SYZYGY probe (known endgames)"
if [ "$WITH_SZ" = "ON" ] && [ -d "${SYZYGY_PATH:-/nonexistent}" ]; then
    if "$BUILD/syzygy_probe" "$SYZYGY_PATH" >>"$REPORT" 2>&1; then
        ok "syzygy_probe (WDL/DTZ correct on known endgames)"
    else
        ko "syzygy_probe FAILED (missing tables? WDL only, no DTZ?)"
    fi
else
    log "  [skip] Syzygy not enabled (SYZYGY_PATH unset or Fathom not vendored)."
fi

# =============================================================================
# 5. Throughput BENCH (sizing — informational)
# =============================================================================
hr "5. Throughput BENCH (run duration estimate)"
if [ "$DEVICE" = "cpu" ]; then
    log "  [skip] DEVICE=cpu: GPU bench not run."
else
    log "--- NPS (network on GPU) ---"
    "$BUILD/bench" gpu --weights-jit "$ENGINE/test_model_jit.pt" --device "$DEVICE" --fp16 true 2>&1 | tee -a "$REPORT" || log "  (bench gpu not available)"
    log ""
    log "--- end-to-end games/hour (libtorch backend) ---"
    "$BUILD/bench" selfplay --backend libtorch --weights-jit "$ENGINE/test_model_jit.pt" \
        --device "$DEVICE" --fp16 true --n-games 40 --n-threads "$JOBS" 2>&1 | tee -a "$REPORT" \
        || log "  (bench selfplay not available)"
    log ""
    log ">>> Use 'games/hour' to estimate the duration: 1M games / (games_hour) hours."
    log ">>> If it's too long, reduce EXPLORE_GAMES/n_simulations/CYCLES BEFORE starting."
fi

# =============================================================================
# 6+7. Conductor DRY-RUN + RESUME (end-to-end loop, ISOLATED folder)
# =============================================================================
hr "6. Conductor DRY-RUN (3 cycles, isolated folder)"
if [ "$DEVICE" = "cpu" ]; then
    log "  [skip] DEVICE=cpu: the conductor uses cuda for training."
else
    DRY="$(mktemp -d)"
    log "  isolated folder: $DRY  (CYCLES=3, EXPLORE_GAMES=20, ARENA_GAMES=16)"
    # cwd = $DRY -> the conductor's relative paths (./saved_games_pgn, ./weights)
    # end up here; ENGINE_EXE is absolute (derived from the conductor's path).
    ( cd "$DRY" && CONDUCTOR_CYCLES=3 CONDUCTOR_EXPLORE_GAMES=20 CONDUCTOR_ARENA_GAMES=16 \
        python3 "$PROJ/conductor.py" >>"$REPORT" 2>&1 )
    rc=$?
    SUM="$DRY/saved_games_pgn/cycle_summary.csv"
    STATE="$DRY/saved_games_pgn/state/run_state.json"
    if [ $rc -ne 0 ]; then ko "conductor exited with rc=$rc"; fi
    [ $rc -eq 0 ] && ok "conductor: 3 cycles completed"
    [ -f "$DRY/weights/best_net_jit.pt" ] && ok "best_net_jit.pt created (promotion)" || ko "best_net_jit.pt MISSING (gating/promotion)"
    [ -f "$DRY/weights/policy_value_net_jit.pt" ] && ok "policy_value_net_jit.pt traced (105-plane jit OK)" || ko "candidate jit MISSING (tracing?)"
    if [ -f "$SUM" ]; then
        rows=$(($(wc -l < "$SUM") - 1))
        [ "$rows" -eq 3 ] && ok "cycle_summary.csv: 3 rows" || ko "cycle_summary.csv: $rows rows (expected 3)"
    else ko "cycle_summary.csv MISSING"; fi
    if [ -f "$STATE" ]; then
        grep -q '"last_completed_cycle": 3' "$STATE" && ok "run_state.json: last_completed_cycle=3" || ko "run_state.json not at 3"
    else ko "run_state.json MISSING"; fi
    if [ "$WITH_SZ" = "ON" ]; then
        grep -q "tablebase=[1-9]" "$REPORT" && ok "Syzygy adjudication active (tablebase>0 in the logs)" \
            || log "  [info] tablebase=0 in the dry-run (few games reach the endgame) — not a failure."
    fi

    hr "7. RESUME (relaunch with CYCLES=5 -> must resume from cycle 4)"
    ( cd "$DRY" && CONDUCTOR_CYCLES=5 CONDUCTOR_EXPLORE_GAMES=20 CONDUCTOR_ARENA_GAMES=16 \
        python3 "$PROJ/conductor.py" >>"$REPORT" 2>&1 )
    rc2=$?
    [ $rc2 -eq 0 ] && ok "relaunch completed (rc=0)" || ko "relaunch rc=$rc2"
    grep -q "RESUMING from cycle 4" "$REPORT" && ok "resumed from cycle 4 (no 1-3 repeat)" || ko "no RESUMING from cycle 4"
    if [ -f "$SUM" ]; then
        rows=$(($(wc -l < "$SUM") - 1))
        [ "$rows" -eq 5 ] && ok "cycle_summary.csv: 5 total rows (no duplicates)" || ko "cycle_summary.csv: $rows rows (expected 5)"
    fi
    rm -rf "$DRY"
fi

# =============================================================================
# SUMMARY
# =============================================================================
hr "PREFLIGHT SUMMARY"
log "  PASS = $PASS    FAIL = $FAIL"
log "  full report: $REPORT"
if [ "$FAIL" -eq 0 ]; then
    log ""; log ">>> PREFLIGHT PASSED — the long run can start (python conductor.py)."
    exit 0
else
    log ""; log ">>> PREFLIGHT FAILED ($FAIL checks) — do NOT start the run until they're all green."
    exit 1
fi
