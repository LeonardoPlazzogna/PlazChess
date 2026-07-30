# conductor.py
# ============================================================
# Replaces the Python prototype's outer loop: orchestrates
# EXPLORE -> TRAIN -> ARENA -> repeat, invoking the C++ executable
# `selfplay_engine` once per phase per cycle, instead of the
# ProcessPoolExecutor the prototype recreated every cycle.
#
# Training stays in PyTorch (train.py) rather than being ported to C++. All
# hyperparameters/schedules live here in Python, in a single source of
# truth, and are passed to the C++ executable as CLI flags.
#
# NOTE ON THE STATE OF THIS PORT: the scheduling logic below (dirichlet,
# draw penalty, resign) was precisely verified against
# the prototype during the rewrite. The SPRT statistic, however, is a
# standard reconstruction (Wald test for binomial proportions with
# p0/p1/alpha/beta) consistent with the known constants (SPRT_P0=0.50,
# SPRT_P1=0.55, SPRT_ALPHA=0.05, SPRT_BETA=0.05), not a byte-for-byte copy
# of the prototype's sprt_decision — and it is only logged, never used to
# gate promotion, which goes through PROMOTE_MIN_SCORE (see below). The
# same applies to the ELO/CSV logging, deliberately minimal here.
# ============================================================

import csv
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import run_training_cycle  # unchanged

# -------------------- Paths --------------------
ENGINE_EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_cpp", "build", "selfplay_engine")
if os.name == "nt":
    ENGINE_EXE += ".exe"

OUT_DIR = "./saved_games_pgn"
DATA_DIR = os.path.join(OUT_DIR, "data")
# Must have an explicit folder: train.py::run_training_cycle does
# os.makedirs(os.path.dirname(weights_path)), which with a "bare" filename
# (dirname == "") raises FileNotFoundError on os.makedirs('').
WEIGHTS_PATH = "./weights/policy_value_net.pt"
os.makedirs(DATA_DIR, exist_ok=True)

# STATE/LOG paths for robustness against interruptions (blackout, crash):
#   STATE_DIR/run_state.json   -> last COMPLETE cycle (source of truth for resuming)
#   STATE_DIR/cycle_{n}.json   -> which PHASES of cycle n are already done (intra-cycle resume)
#   LOG_DIR/run_*.log          -> persistent, timestamped operational log
#   OUT_DIR/cycle_summary.csv  -> one row per cycle (duration, arena, promotion, ELO)
STATE_DIR = os.path.join(OUT_DIR, "state")
LOG_DIR = os.path.join(OUT_DIR, "logs")
RUN_STATE = os.path.join(STATE_DIR, "run_state.json")
SUMMARY_CSV = os.path.join(OUT_DIR, "cycle_summary.csv")
os.makedirs(STATE_DIR, exist_ok=True)

log = logging.getLogger("conductor")

# -------------------- Constants (exact values from the prototype) --------------------
# CYCLES/EXPLORE_GAMES/ARENA_GAMES can be overridden via env (useful for
# preflight.sh's dry-run and for configuring the run without editing the file).
BASE_SEED = 42
CYCLES = int(os.environ.get("CONDUCTOR_CYCLES", "1000"))
HEURISTIC_CYCLES = 1
EXPLORE_GAMES = int(os.environ.get("CONDUCTOR_EXPLORE_GAMES", "1000"))
ARENA_GAMES = int(os.environ.get("CONDUCTOR_ARENA_GAMES", "96"))
MAX_PLIES = 200
ARENA_MAX_PLIES = 200
EPOCHS = 1

OPEN_POLICY_PLIES_EXPLORE = 8
OPEN_POLICY_PLIES_ARENA = 6
USE_OPENING_BOOK = True
BOOK_PLIES = 12
BOOK_PROB = 0.6
EXPLORE_QUICKDRAW_HALFMOVES = 120
ARENA_QUICKDRAW_HALFMOVES = 100
MAX_SAMPLES_PER_GAME = 180
SKIP_LATE_SHUFFLE_THRESHOLD = 70
POLICY_SMOOTH_EPS = 0.03
EXPLORE_POLICY_EPS = 0.01
RESIGN_AFTER_PLIES = 24
RESIGN_VALUE = -0.90
RESIGN_CONSEC_PLY = 8

DIRI_ALPHA_START, DIRI_ALPHA_END = 0.30, 0.10
DIRI_EPS_START, DIRI_EPS_END = 0.25, 0.10
DIRI_HOLD_CYCLES = 3
DIRI_DECAY_END = 16

SPRT_P0, SPRT_P1 = 0.50, 0.55
SPRT_ALPHA, SPRT_BETA = 0.05, 0.05

# --- Promotion gating ---
# The arena used to play candidate-vs-itself (a meaningless SPRT) and
# FORCE_PROMOTE=1 always promoted -> risk of regressions. Now there's a
# CHAMPION model (best_net): self-play and the arena use it, and the
# candidate replaces it ONLY if it beats it. During warmup, always promote
# to get the scale started.
#
# SINGLE-4090 BUDGET: the arena is pure overhead (no training data), so
# ARENA_GAMES stays modest (96 = ~10% of self-play). With so few games the
# STRICT SPRT almost never reaches an accept (it would need hundreds of
# games) and the champion would get stuck. So gating uses a WIN-RATE
# THRESHOLD on a fixed N: promote if the arena score >= PROMOTE_MIN_SCORE.
# Decided every cycle, cheap, and with score>0.5 the champion doesn't
# regress on average. (The SPRT is still computed, but only informationally,
# in the log.)
PROMOTE_WARMUP_CYCLES = 15
PROMOTE_MIN_SCORE = 0.53   # minimum arena score (win+0.5*draw) to promote after warmup
BEST_WEIGHTS_PATH = "./weights/best_net.pt"

# --- WINDOWED replay buffer ---
# Training reviews the last REPLAY_WINDOW_CYCLES cycles of data (not just the
# latest one): more sample reuse, more gradient steps per cycle, less
# forgetting. PRUNE_OLD_DATA deletes data older than the window (disk bound).
REPLAY_WINDOW_CYCLES = 6
PRUNE_OLD_DATA = True

# --- Learning-rate schedule OVER THE RUN ---
# Previously effectively constant at 1e-3 (with EPOCHS=1 train.py's internal
# scheduler is a no-op). Now: LR_BASE for LR_HOLD_CYCLES cycles, then cosine
# decay down to LR_FLOOR by LR_DECAY_END_CYCLE, constant after that.
LR_BASE = 1e-3
LR_FLOOR = 5e-5
LR_HOLD_CYCLES = 40
LR_DECAY_END_CYCLE = 400

# --- Anchored evaluation (evaluate_anchors.py) ---
# Measures the candidate's ABSOLUTE STRENGTH against fixed-strength anchors
# (cycle-1 heuristic = ELO 0, plus the frozen historical checkpoints in the
# registry). It is SEPARATE from the SPRT arena: the arena decides whether to
# promote (candidate vs current model), this measures WHERE we are on the
# strength scale. ANCHOR_EVAL_EVERY=0 disables it.
# Single-4090 budget: anchor eval is a measurement (no data produced), so
# it's kept light. Amortized cost ~= (1 + ANCHOR_KEEP) * ANCHOR_EVAL_GAMES /
# ANCHOR_EVAL_EVERY games/cycle. With the values below: ~(1+2)*60/10 = 18/cycle.
ANCHOR_EVAL_EVERY = 10       # how often to measure the anchored ELO, in cycles (0 = never)
ANCHOR_EVAL_GAMES = 60       # games per anchor
ANCHOR_ARCHIVE_EVERY = 10    # how often to freeze the champion as a new checkpoint-anchor, in cycles
ANCHOR_KEEP = 2              # how many checkpoint-anchors to keep in the registry

# --- Syzygy tablebases (endgame adjudication, evaluate/selfplay) ---
# Folder with the .rtbw/.rtbz files. Empty = disabled. Requires a binary
# built with -DWITH_SYZYGY=ON and vendored Fathom (see
# engine_cpp/third_party/fathom/README.md). Can be overridden via the
# SYZYGY_PATH environment variable without touching the code.
SYZYGY_PATH = os.environ.get("SYZYGY_PATH", "")
# Part 2: policy rescoring with DTZ (endgame samples with a perfect policy).
# Requires the DTZ tables (larger than WDL alone). "1"/"true" to enable.
SYZYGY_RESCORE = os.environ.get("SYZYGY_RESCORE", "").lower() in ("1", "true", "yes")
SYZYGY_RESCORE_PLIES = int(os.environ.get("SYZYGY_RESCORE_PLIES", "8"))

# --- PGN export of the played games ---
# Off by default: training consumes the .npz, so the PGNs only serve to
# inspect what the engine actually plays. Useful on a short run or a
# diagnostic cycle, heavy at EXPLORE_GAMES=1000 per cycle.
SAVE_PGN = os.environ.get("CONDUCTOR_SAVE_PGN", "").lower() in ("1", "true", "yes")

# Per-phase SearchConfig (exact values from the prototype)
CFG_EXPLORE = dict(
    n_simulations=400, c_puct=1.5, max_depth=64, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.30, root_dirichlet_eps=0.25,
    early_stop_enabled=True, early_stop_check_every=15, early_stop_min_visits=50,
    early_stop_best_ratio=0.75, repeat_penalty_at_root=0.15,
)
CFG_ARENA = dict(
    n_simulations=600, c_puct=1.1, max_depth=48, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.08, root_dirichlet_eps=0.0,
    early_stop_enabled=True, early_stop_check_every=12, early_stop_min_visits=48,
    early_stop_best_ratio=0.7, repeat_penalty_at_root=0.10,
)


# ------------------------------------------------------------------
# Persistent logging + resume state
# ------------------------------------------------------------------
def setup_logging():
    """Configures the 'conductor' logger, tee'd to a timestamped FILE +
    stdout, so a multi-day run's log survives the terminal being closed."""
    os.makedirs(LOG_DIR, exist_ok=True)
    logfile = os.path.join(LOG_DIR, time.strftime("run_%Y%m%d_%H%M%S.log"))
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(logfile, encoding="utf-8"); fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.addHandler(fh); log.addHandler(sh)
    log.info(f"=== log run -> {logfile} ===")
    return logfile


def run_logged(args):
    """Runs a subprocess, streaming its stdout/stderr INTO the log (file +
    console), line by line in real time. This way the C++ binary's output
    (EXPLORE/ARENA progress) also ends up in the log file, not just the
    console. check=True: raises if the process fails."""
    log.info("[exec] " + " ".join(str(x) for x in args))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in proc.stdout:
        log.info(line.rstrip())
    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args)


def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)  # atomic: run-state is never left truncated


def load_run_state() -> dict:
    if os.path.exists(RUN_STATE):
        try:
            with open(RUN_STATE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"last_completed_cycle": 0}


def save_run_state(last_completed_cycle: int):
    _atomic_write_json(RUN_STATE, {"last_completed_cycle": last_completed_cycle})


def _cycle_state_path(n: int) -> str:
    return os.path.join(STATE_DIR, f"cycle_{n}.json")


def load_cycle_state(n: int) -> dict:
    p = _cycle_state_path(n)
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def mark_phase(n: int, phase: str, info=True):
    """Marks a PHASE of cycle n as completed (explore/train/arena/anchor),
    saving any data useful for resuming (e.g. the arena result)."""
    st = load_cycle_state(n)
    st[phase] = info
    _atomic_write_json(_cycle_state_path(n), st)


def append_cycle_summary(row: dict):
    header = ["timestamp", "cycle", "backend", "dur_min", "explore_games",
              "arena_wa", "arena_draws", "arena_wl", "promote",
              "anchored_elo", "anchored_elo_lo", "anchored_elo_hi"]
    new = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})


def get_draw_penalty(cycle: int) -> float:
    return 0.12 if cycle <= 10 else 0.05


def explore_dirichlet_schedule(cycle: int):
    """Hold at the initial value for DIRI_HOLD_CYCLES cycles, then linear
    decay down to DIRI_DECAY_END, constant after that — same semantics as
    described for the original project (see the module note)."""
    if cycle <= DIRI_HOLD_CYCLES:
        return DIRI_ALPHA_START, DIRI_EPS_START
    if cycle >= DIRI_DECAY_END:
        return DIRI_ALPHA_END, DIRI_EPS_END
    frac = (cycle - DIRI_HOLD_CYCLES) / float(DIRI_DECAY_END - DIRI_HOLD_CYCLES)
    alpha = DIRI_ALPHA_START + frac * (DIRI_ALPHA_END - DIRI_ALPHA_START)
    eps = DIRI_EPS_START + frac * (DIRI_EPS_END - DIRI_EPS_START)
    return alpha, eps


def sprt_decision(wins: int, draws: int, losses: int):
    """Wald SPRT test for a binomial proportion (H0: p=SPRT_P0 vs
    H1: p=SPRT_P1), with draws counted as half a point (the same standard
    scheme used for arena "points" = wins + 0.5*draws).
    Returns 'accept' (promote), 'reject' (discard) or 'continue'."""
    n = wins + draws + losses
    if n == 0:
        return "continue"
    score = wins + 0.5 * draws
    p0, p1 = SPRT_P0, SPRT_P1
    eps = 1e-9
    p0 = min(max(p0, eps), 1 - eps)
    p1 = min(max(p1, eps), 1 - eps)

    llr = score * math.log(p1 / p0) + (n - score) * math.log((1 - p1) / (1 - p0))
    upper = math.log((1 - SPRT_BETA) / SPRT_ALPHA)
    lower = math.log(SPRT_BETA / (1 - SPRT_ALPHA))
    if llr >= upper:
        return "accept"
    if llr <= lower:
        return "reject"
    return "continue"


def search_config_flags(cfg: dict, prefix: str = "") -> list:
    flags = []
    for key, val in cfg.items():
        flag = "--" + prefix + key.replace("_", "-")
        flags += [flag, str(val)]
    return flags


def run_explore(cycle: int, n_games: int, n_threads: int, backend: str, weights_jit: str) -> str:
    out_dir = os.path.join(DATA_DIR, f"cycle_{cycle}")
    os.makedirs(out_dir, exist_ok=True)

    use_net_explore = backend == "libtorch"
    alpha, eps = explore_dirichlet_schedule(cycle)
    cfg = dict(CFG_EXPLORE)
    cfg["root_dirichlet_alpha"] = alpha
    cfg["root_dirichlet_eps"] = eps

    resign_enable = cycle > 6  # (phase != EXPLORE) or (cycle>6); here phase==EXPLORE always

    args = [
        ENGINE_EXE, "--mode", "explore", "--cycle", str(cycle),
        "--n-games", str(n_games), "--n-threads", str(n_threads),
        "--backend", backend, "--out-dir", out_dir,
        "--base-seed", str(BASE_SEED + (cycle - 1) * 100000),
        "--max-plies", str(MAX_PLIES), "--open-policy-plies", str(OPEN_POLICY_PLIES_EXPLORE),
        "--use-opening-book", "true" if USE_OPENING_BOOK else "false",
        "--book-plies", str(BOOK_PLIES), "--book-prob", str(BOOK_PROB),
        "--quickdraw-halfmoves", str(EXPLORE_QUICKDRAW_HALFMOVES),
        "--resign-enable", "true" if resign_enable else "false",
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(RESIGN_VALUE),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY),
        "--draw-penalty", str(get_draw_penalty(cycle)),
        "--policy-smooth-eps", str(POLICY_SMOOTH_EPS), "--policy-eps", str(EXPLORE_POLICY_EPS),
        "--max-samples-per-game", str(MAX_SAMPLES_PER_GAME),
        "--skip-late-shuffle-threshold", str(SKIP_LATE_SHUFFLE_THRESHOLD),
    ] + search_config_flags(cfg)

    if SAVE_PGN:
        args += ["--save-pgn", "true"]

    if use_net_explore:
        args += ["--weights-jit", weights_jit, "--device", "cuda", "--fp16", "true"]

    # Syzygy tablebase adjudication (if configured and the binary is built
    # with WITH_SYZYGY). Passes the tables folder; the engine loads whatever
    # it finds and adjudicates endgames with <= N pieces. Empty = disabled.
    if SYZYGY_PATH:
        args += ["--syzygy-path", SYZYGY_PATH]
        # Part 2: policy rescoring with DTZ (explore only: generates data).
        if SYZYGY_RESCORE:
            args += ["--syzygy-rescore", "true", "--syzygy-rescore-plies", str(SYZYGY_RESCORE_PLIES)]

    log.info(f"[conductor] EXPLORE cycle={cycle} backend={backend} games={n_games} threads={n_threads}")
    run_logged(args)
    return out_dir


def run_arena(cycle: int, n_games: int, n_threads: int, backend: str,
              weights_jit_a: str, weights_jit_b: str) -> dict:
    sprt_out = os.path.join(OUT_DIR, f"arena_result_c{cycle}.json")
    args = [
        ENGINE_EXE, "--mode", "arena", "--cycle", str(cycle),
        "--n-games", str(n_games), "--n-threads", str(n_threads),
        "--backend", backend, "--sprt-out", sprt_out,
        "--base-seed", str(BASE_SEED + cycle * 999983),
        "--max-plies", str(ARENA_MAX_PLIES), "--open-policy-plies", str(OPEN_POLICY_PLIES_ARENA),
        "--quickdraw-halfmoves", str(ARENA_QUICKDRAW_HALFMOVES),
        "--resign-enable", "true",
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(RESIGN_VALUE),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY),
    ] + search_config_flags(CFG_ARENA) + search_config_flags(CFG_ARENA, prefix="opp-")

    if SAVE_PGN:
        args += ["--save-pgn", "true", "--out-dir", OUT_DIR]

    if backend == "libtorch":
        args += ["--weights-jit", weights_jit_a, "--weights-jit-opponent", weights_jit_b,
                  "--device", "cuda", "--fp16", "true"]

    # Tablebase adjudication in the arena too (SPRT): exact endgames + shorter
    # games, consistent with explore.
    if SYZYGY_PATH:
        args += ["--syzygy-path", SYZYGY_PATH]

    log.info(f"[conductor] ARENA cycle={cycle} backend={backend} games={n_games} threads={n_threads}")
    run_logged(args)
    with open(sprt_out) as f:
        return json.load(f)


def _resume_start_cycle() -> int:
    """Cycle to (re)start from. Source of truth: run_state.json. If absent
    (a run started before this system existed), attempts a best-effort
    bootstrap from the training checkpoint: if it exists at cycle K, training
    up to K is done, so we resume from K marking explore/train as already
    complete (only arena/anchor remain)."""
    state = load_run_state()
    last = int(state.get("last_completed_cycle", 0))
    if last > 0:
        return last + 1

    ckpt = WEIGHTS_PATH.replace(".pt", "_checkpoint.pt")
    if os.path.exists(ckpt):
        try:
            import torch
            k = int(torch.load(ckpt, map_location="cpu").get("cycle", 0))
            if k >= 1 and not load_cycle_state(k):
                mark_phase(k, "explore")
                mark_phase(k, "train")
                log.info(f"[conductor] bootstrap from checkpoint: resuming from cycle {k} "
                         f"(explore/train already done, arena/anchor missing)")
                return k
        except Exception as e:
            log.info(f"[conductor] could not read the cycle from the checkpoint ({e}); starting from 1")
    return 1


def lr_for_cycle(cycle: int) -> float:
    """Learning rate for the cycle: constant LR_BASE during warmup, then
    cosine decay down to LR_FLOOR, constant after that."""
    if cycle <= LR_HOLD_CYCLES:
        return LR_BASE
    if cycle >= LR_DECAY_END_CYCLE:
        return LR_FLOOR
    frac = (cycle - LR_HOLD_CYCLES) / float(LR_DECAY_END_CYCLE - LR_HOLD_CYCLES)
    return LR_FLOOR + 0.5 * (LR_BASE - LR_FLOOR) * (1.0 + math.cos(math.pi * frac))


def collect_window_data(cycle: int):
    """.npz files from the last REPLAY_WINDOW_CYCLES cycles (replay window).
    Returns (file_list, oldest_included_cycle)."""
    lo = max(1, cycle - REPLAY_WINDOW_CYCLES + 1)
    files = []
    for c in range(lo, cycle + 1):
        d = os.path.join(DATA_DIR, f"cycle_{c}")
        if os.path.isdir(d):
            for root, _, fs in os.walk(d):
                files += [os.path.join(root, f) for f in fs if f.endswith(".npz")]
    return files, lo


def prune_old_data(window_lo: int):
    """Removes the data folders of cycles older than the current window
    (never used by training again) to bound disk usage."""
    if not os.path.isdir(DATA_DIR):
        return
    for name in os.listdir(DATA_DIR):
        if not name.startswith("cycle_"):
            continue
        try:
            c = int(name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if c < window_lo:
            shutil.rmtree(os.path.join(DATA_DIR, name), ignore_errors=True)


def promote_to_best():
    """The candidate (WEIGHTS_PATH + _jit) becomes the new CHAMPION
    (best_net), with an ATOMIC copy (tmp + os.replace: a crash doesn't
    corrupt the champion, which is the self-play generator). Idempotent ->
    safe on resume."""
    os.makedirs(os.path.dirname(BEST_WEIGHTS_PATH) or ".", exist_ok=True)
    pairs = [
        (WEIGHTS_PATH, BEST_WEIGHTS_PATH),
        (WEIGHTS_PATH.replace(".pt", "_jit.pt"), BEST_WEIGHTS_PATH.replace(".pt", "_jit.pt")),
    ]
    for src, dst in pairs:
        if os.path.exists(src):
            tmp = dst + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)


def main():
    setup_logging()
    n_threads = os.cpu_count() or 4
    device = "cuda"
    best_jit_path = BEST_WEIGHTS_PATH.replace(".pt", "_jit.pt")

    start_cycle = _resume_start_cycle()
    if start_cycle > 1:
        log.info(f"[conductor] RESUMING from cycle {start_cycle} (last completed: {start_cycle - 1})")

    for cycle in range(start_cycle, CYCLES + 1):
        t0 = time.time()
        use_net = cycle > HEURISTIC_CYCLES
        backend = "libtorch" if use_net else "heuristic"
        jit_weights = WEIGHTS_PATH.replace(".pt", "_jit.pt")   # candidate = last trained
        # Self-play generator and arena opponent = CHAMPION (best), if it
        # exists; otherwise the last trained model (bootstrap, before the
        # 1st promotion).
        champion_jit = best_jit_path if os.path.exists(best_jit_path) else jit_weights
        cyst = load_cycle_state(cycle)  # phases of THIS cycle already completed

        # --- EXPLORE (self-play generated by the CHAMPION) ---
        if cyst.get("explore"):
            log.info(f"[conductor] cycle {cycle}: EXPLORE already completed, skipping.")
        else:
            run_explore(cycle, EXPLORE_GAMES, n_threads, backend, champion_jit)
            mark_phase(cycle, "explore")

        # --- TRAIN (replay window + scheduled LR) ---
        if cyst.get("train"):
            log.info(f"[conductor] cycle {cycle}: TRAIN already completed, skipping.")
        else:
            data_files, window_lo = collect_window_data(cycle)
            lr = lr_for_cycle(cycle)
            log.info(f"[conductor] TRAIN cycle={cycle} window=cycles[{window_lo}..{cycle}] "
                     f"npz_files={len(data_files)} lr={lr:.2e}")
            run_training_cycle(data_files, WEIGHTS_PATH, EPOCHS, batch_size=4096,
                                base_lr=lr, device=device, current_cycle=cycle)
            mark_phase(cycle, "train")
            if PRUNE_OLD_DATA:
                prune_old_data(window_lo)

        # --- ARENA (candidate vs CHAMPION) + PROMOTION + ANCHORS ---
        result, promote, anchored = None, None, {}
        if use_net:
            # Opponent = frozen champion (or the latest one, during
            # bootstrap). Computed NOW: the champion doesn't change during
            # the cycle (promotion happens at the end of the cycle).
            opponent_jit = best_jit_path if os.path.exists(best_jit_path) else jit_weights
            if cyst.get("arena"):
                result = cyst["arena"]  # saved result: no re-run
                log.info(f"[conductor] cycle {cycle}: ARENA already completed ({result}), skipping.")
            else:
                result = run_arena(cycle, ARENA_GAMES, n_threads, backend,
                                    weights_jit_a=jit_weights, weights_jit_b=opponent_jit)
                mark_phase(cycle, "arena", result)
            # WIN-RATE THRESHOLD gating (suited to few arena games on a
            # single GPU). The SPRT is only informational in the log.
            n_arena = result["wins_a"] + result["draws"] + result["wins_b"]
            score = (result["wins_a"] + 0.5 * result["draws"]) / n_arena if n_arena else 0.0
            in_warmup = cycle <= PROMOTE_WARMUP_CYCLES
            promote = in_warmup or score >= PROMOTE_MIN_SCORE
            sprt = sprt_decision(result["wins_a"], result["draws"], result["wins_b"])
            log.info(f"[conductor] ARENA cycle={cycle} -> {result} score={score:.3f} "
                     f"threshold={PROMOTE_MIN_SCORE} (sprt={sprt}) warmup={in_warmup} promote={promote}")

            # Promotion: the candidate becomes the new CHAMPION. Idempotent:
            # safe even if this block is re-run on resume.
            if promote:
                promote_to_best()
                log.info(f"[conductor] cycle {cycle}: candidate PROMOTED to champion (best_net).")

            # --- ANCHORED EVALUATION (absolute ELO) of the CHAMPION ---
            # Measures the strength of the model that actually PLAYS (the
            # champion), on a comparable scale. Doesn't affect promotion.
            # Skipped if already done (the ELO CSV is APPEND-only).
            champ_now = best_jit_path if os.path.exists(best_jit_path) else jit_weights
            do_anchor = ANCHOR_EVAL_EVERY and cycle % ANCHOR_EVAL_EVERY == 0
            if do_anchor and not cyst.get("anchor"):
                import evaluate_anchors as ea
                anchors = ea.default_anchors() + ea.load_registry()
                summary = ea.evaluate(champ_now, cycle, anchors=anchors,
                                       n_games=ANCHOR_EVAL_GAMES, n_threads=n_threads,
                                       device=device, fp16=True)
                if summary["combined"]:
                    c = summary["combined"]
                    anchored = dict(anchored_elo=round(c["anchored_elo"], 1),
                                    anchored_elo_lo=round(c["anchored_elo_lo"], 1),
                                    anchored_elo_hi=round(c["anchored_elo_hi"], 1))
                    log.info(f"[conductor] anchored ELO c{cycle} ~ {c['anchored_elo']:.0f} "
                             f"[{c['anchored_elo_lo']:.0f}..{c['anchored_elo_hi']:.0f}]")
                    # Freeze the CHAMPION as a new checkpoint-anchor (a
                    # nearby-strength reference for future cycles, tight CI).
                    if ANCHOR_ARCHIVE_EVERY and cycle % ANCHOR_ARCHIVE_EVERY == 0:
                        ea.archive_checkpoint(champ_now, cycle, c["anchored_elo"],
                                              sims=ea.EVAL_CFG["n_simulations"], keep=ANCHOR_KEEP)
                        log.info(f"[conductor] checkpoint-anchor c{cycle} frozen "
                                 f"(ELO ~ {c['anchored_elo']:.0f})")
                mark_phase(cycle, "anchor", anchored or True)
            elif cyst.get("anchor") and isinstance(cyst["anchor"], dict):
                anchored = cyst["anchor"]  # resumes the already-measured ELO for the summary

        # --- COMPLETE cycle: summary + atomic advance of the run-state ---
        dt = time.time() - t0
        append_cycle_summary(dict(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), cycle=cycle, backend=backend,
            dur_min=round(dt / 60, 1), explore_games=EXPLORE_GAMES,
            arena_wa=(result or {}).get("wins_a", ""), arena_draws=(result or {}).get("draws", ""),
            arena_wl=(result or {}).get("wins_b", ""),
            promote=("" if promote is None else int(bool(promote))),
            **anchored))
        save_run_state(cycle)
        log.info(f"[conductor] Cycle {cycle}/{CYCLES} completed in {dt / 60:.1f} min\n")


if __name__ == "__main__":
    main()
