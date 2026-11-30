# conductor.py
# ============================================================
# The training loop: EXPLORE -> TRAIN -> ARENA -> repeat. Each engine phase
# runs the C++ executable `selfplay_engine`; training runs in PyTorch
# (train.py). The settings live here and reach the engine as command-line
# flags.
# ============================================================

import csv
import gzip
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

# Underpromotions (CONDUCTOR_UNDERPROMOTION=1): every engine phase plays with
# --underpromotion (a promotion is four moves, the data carry the promotion
# target) and the network has its promotion head. Training, the anchored
# evaluation and the Stockfish ladder read PLAZ_UNDERPROMOTION, set here
# before train.py is imported. Only a new run can switch it
# (train.check_same_head).
UNDERPROMOTION = os.environ.get("CONDUCTOR_UNDERPROMOTION", "").lower() in ("1", "true", "yes")
if os.environ.get("PLAZ_UNDERPROMOTION", "1" if UNDERPROMOTION else "0") != ("1" if UNDERPROMOTION else "0"):
    sys.exit("[conductor] PLAZ_UNDERPROMOTION disagrees with CONDUCTOR_UNDERPROMOTION: set CONDUCTOR_UNDERPROMOTION only")
os.environ["PLAZ_UNDERPROMOTION"] = "1" if UNDERPROMOTION else "0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import run_training_cycle
from train import _cache_complete as train_cache_complete
import data_archive
import value_check


def release_training_gpu_memory() -> None:
    """Hands back to the driver the GPU memory PyTorch keeps after training
    (allocator blocks, torch.compile's buffers and CUDA graph pools), so that
    the next engine subprocess has the card's memory. The trained weights are
    already on disk."""
    import gc
    import torch
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        log.info(f"[conductor] GPU memory after training: "
                 f"{torch.cuda.memory_reserved() / 2**20:.0f} MiB reserved by this process")

# -------------------- Paths --------------------
ENGINE_EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_cpp", "build", "selfplay_engine")

OUT_DIR = "./saved_games_pgn"
DATA_DIR = os.path.join(OUT_DIR, "data")
# Every game played, with CONDUCTOR_SAVE_PGN: explore_c<N>.pgn.gz and
# arena_c<N>.pgn.gz, outside the data folders that are pruned.
GAMES_DIR = os.path.join(OUT_DIR, "games")
ARCHIVE_DIR = os.path.join(OUT_DIR, "archive")  # cycles out of the window, compressed
# Must have an explicit folder: train.py::run_training_cycle does
# os.makedirs(os.path.dirname(weights_path)), which with a "bare" filename
# (dirname == "") raises FileNotFoundError on os.makedirs('').
WEIGHTS_PATH = "./weights/policy_value_net.pt"
os.makedirs(DATA_DIR, exist_ok=True)

# State and log files, for resuming after an interruption:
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

# -------------------- Settings --------------------
# CYCLES/EXPLORE_GAMES/ARENA_GAMES/THREADS/FLUSH_US can be overridden via env.
# Seed of the run's explore and arena games (each cycle and arena block
# derives its own from it). The anchors keep their own fixed seed
# (evaluate_anchors.py).
BASE_SEED = int(os.environ.get("CONDUCTOR_BASE_SEED", "42"))
CYCLES = int(os.environ.get("CONDUCTOR_CYCLES", "1000"))
HEURISTIC_CYCLES = 1
EXPLORE_GAMES = int(os.environ.get("CONDUCTOR_EXPLORE_GAMES", "1000"))
# Explore games per engine run: a cycle is played in runs of at most
# EXPLORE_CHUNK_GAMES games (0 = a single run), which bounds the samples the
# engine holds in memory. Each game keeps the seed it would have in a single
# run.
EXPLORE_CHUNK_GAMES = int(os.environ.get("CONDUCTOR_EXPLORE_CHUNK_GAMES", "0"))
ARENA_GAMES = int(os.environ.get("CONDUCTOR_ARENA_GAMES", "96"))
# Arena games after warmup when the arena is one fixed block (see below).
# Defaults to ARENA_GAMES.
ARENA_GAMES_POST_WARMUP = int(os.environ.get("CONDUCTOR_ARENA_GAMES_POST_WARMUP", str(ARENA_GAMES)))
# After warmup the arena is a sequential test: blocks of ARENA_BLOCK_GAMES
# games, stopped as soon as the SPRT (SPRT_P0 vs SPRT_P1 on all the games so
# far) accepts or rejects, at most ARENA_MAX_GAMES games; if it is still
# undecided there, PROMOTE_MIN_SCORE on all of them decides. Setting
# CONDUCTOR_ARENA_GAMES_POST_WARMUP alone makes it one fixed block of that
# many games.
_fixed_post = "CONDUCTOR_ARENA_GAMES_POST_WARMUP" in os.environ
ARENA_BLOCK_GAMES = int(os.environ.get("CONDUCTOR_ARENA_BLOCK_GAMES",
                                       str(ARENA_GAMES_POST_WARMUP) if _fixed_post else "96"))
ARENA_MAX_GAMES = int(os.environ.get("CONDUCTOR_ARENA_MAX_GAMES",
                                     str(ARENA_GAMES_POST_WARMUP) if _fixed_post else "384"))
# Arena trees follow both sides' moves (engine --arena-reuse-tree): each
# search starts from what that side's previous search explored, as in
# explore. The anchored evaluation (evaluate_anchors.py) uses fresh trees.
ARENA_REUSE_TREE = os.environ.get("CONDUCTOR_ARENA_REUSE_TREE", "1").lower() in ("1", "true", "yes")
# Engine threads for explore, arena and the anchored evaluation. Default: one
# per logical core. Each thread plays one game at a time, so more threads
# make bigger batches for the GPU.
THREADS = int(os.environ.get("CONDUCTOR_THREADS", str(os.cpu_count() or 4)))
# The engine's batch-gathering window, in microseconds (selfplay_engine
# --flush-us), for explore and for the arena.
EXPLORE_FLUSH_US = int(os.environ.get("CONDUCTOR_FLUSH_US", "0"))
ARENA_FLUSH_US = int(os.environ.get("CONDUCTOR_ARENA_FLUSH_US", "1000"))
# Resignation calibration: a fraction of the explore games is played with
# resignation disabled, and the engine reports how often the side that met
# the resign condition did not go on to lose (a false resignation). When
# those exceed RESIGN_FP_MAX, the next cycle plays every game with
# resignation disabled, until the measured rate drops back below.
# RESIGN_FP_MAX = 0 turns that off.
RESIGN_DISABLE_PROB = float(os.environ.get("CONDUCTOR_RESIGN_DISABLE_PROB", "0.1"))
RESIGN_FP_MAX = float(os.environ.get("CONDUCTOR_RESIGN_FP_MAX", "0.05"))
# Adaptive resignation threshold: each cycle (explore and arena) uses the
# highest threshold at which the calibration games of the last
# RESIGN_POOL_CYCLES cycles show at most RESIGN_TARGET_FP wrong would-be
# resignations, with at least RESIGN_MIN_WOULD of them (searched between
# -0.99 and -0.50). "At most" is the one-sided upper confidence bound
# (Wilson, z = RESIGN_CONFIDENCE_Z). If none qualifies the threshold is
# -1.0: nobody resigns, while the calibration games keep measuring. A cycle
# whose predecessor left no data falls back to the suspension above.
RESIGN_ADAPTIVE = os.environ.get("CONDUCTOR_RESIGN_ADAPTIVE", "").lower() in ("1", "true", "yes")
RESIGN_TARGET_FP = float(os.environ.get("CONDUCTOR_RESIGN_TARGET_FP", "0.05"))
RESIGN_MIN_WOULD = int(os.environ.get("CONDUCTOR_RESIGN_MIN_WOULD", "20"))
RESIGN_POOL_CYCLES = int(os.environ.get("CONDUCTOR_RESIGN_POOL_CYCLES", "3"))
RESIGN_CONFIDENCE_Z = float(os.environ.get("CONDUCTOR_RESIGN_CONFIDENCE_Z", "1.645"))
# Ply limit of the explore games (a game reaching it is a draw).
MAX_PLIES = int(os.environ.get("CONDUCTOR_MAX_PLIES", "200"))
ARENA_MAX_PLIES = 200
EPOCHS = 1

# Explore plies played by the policy alone, whose policy target is the
# network's own policy (no search); 0 searches from the first move.
OPEN_POLICY_PLIES_EXPLORE = int(os.environ.get("CONDUCTOR_OPEN_POLICY_PLIES_EXPLORE", "8"))
OPEN_POLICY_PLIES_ARENA = 6
USE_OPENING_BOOK = True
BOOK_PLIES = int(os.environ.get("CONDUCTOR_BOOK_PLIES", "12"))
BOOK_PROB = float(os.environ.get("CONDUCTOR_BOOK_PROB", "0.6"))
# A book file (engine --book-file, e.g. the Lichess openings converted by
# engine_cpp/tools/book_from_tsv) in place of the built-in lines, and a
# random book exit from this ply on (--book-min-plies; -1: after BOOK_PLIES
# or at the line's end). Explore only.
BOOK_FILE = os.environ.get("CONDUCTOR_BOOK_FILE", "")
BOOK_MIN_PLIES = int(os.environ.get("CONDUCTOR_BOOK_MIN_PLIES", "-1"))
EXPLORE_QUICKDRAW_HALFMOVES = 120
ARENA_QUICKDRAW_HALFMOVES = 100
SKIP_LATE_SHUFFLE_THRESHOLD = 70
POLICY_SMOOTH_EPS = 0.03
EXPLORE_POLICY_EPS = 0.01
RESIGN_AFTER_PLIES = 24
# Explore: after this many plies the searched move is the most visited one
# (temperature 0). 0 = the temperature schedule to the end of the game.
TEMP_ZERO_AFTER_PLY = int(os.environ.get("CONDUCTOR_TEMP_ZERO_AFTER_PLY", "30"))
# What resignation is decided on: "search" = the root value of the side's own
# search; "net" = a network evaluation of the position after each move.
RESIGN_SOURCE = os.environ.get("CONDUCTOR_RESIGN_SOURCE", "search")
RESIGN_VALUE = -0.90
RESIGN_CONSEC_PLY = 8

DIRI_ALPHA_START, DIRI_ALPHA_END = 0.30, 0.10
DIRI_EPS_START, DIRI_EPS_END = 0.25, 0.10
DIRI_HOLD_CYCLES = 3
DIRI_DECAY_END = 16

# The post-warmup arena tests H0: p = SPRT_P0 against H1: p = SPRT_P1 (by
# default 0.50 against 0.55: is the candidate stronger?). For "is it at least
# as strong?": CONDUCTOR_SPRT_P0=0.45, CONDUCTOR_SPRT_P1=0.50 and
# CONDUCTOR_PROMOTE_MIN_SCORE=0.475 for the undecided case.
SPRT_P0 = float(os.environ.get("CONDUCTOR_SPRT_P0", "0.50"))
SPRT_P1 = float(os.environ.get("CONDUCTOR_SPRT_P1", "0.55"))
SPRT_ALPHA, SPRT_BETA = 0.05, 0.05

# --- Promotion gating ---
# Self-play and the arena use the CHAMPION (best_net); the candidate replaces
# it only if it passes the arena. During the first PROMOTE_WARMUP_CYCLES
# cycles it is promoted unless it scores under WARMUP_MIN_SCORE.
PROMOTE_WARMUP_CYCLES = int(os.environ.get("CONDUCTOR_PROMOTE_WARMUP_CYCLES", "15"))
# minimum arena score (win+0.5*draw) to promote after warmup, when the SPRT is undecided
PROMOTE_MIN_SCORE = float(os.environ.get("CONDUCTOR_PROMOTE_MIN_SCORE", "0.53"))
# During warmup, a candidate scoring under this against the champion is not
# promoted.
WARMUP_MIN_SCORE = float(os.environ.get("CONDUCTOR_WARMUP_MIN_SCORE", "0.40"))
# With CONDUCTOR_GATE=guard the post-warmup gate is a guard against a broken
# candidate: one arena of GUARD_GAMES games, promotion when the score is at
# least GUARD_MIN_SCORE.
GATE = os.environ.get("CONDUCTOR_GATE", "sprt")
if GATE not in ("sprt", "guard"):
    raise SystemExit(f"CONDUCTOR_GATE must be sprt or guard, not {GATE!r}")
GUARD_GAMES = int(os.environ.get("CONDUCTOR_GUARD_GAMES", str(ARENA_GAMES)))
GUARD_MIN_SCORE = float(os.environ.get("CONDUCTOR_GUARD_MIN_SCORE", "0.45"))
BEST_WEIGHTS_PATH = "./weights/best_net.pt"

# --- WINDOWED replay buffer ---
# Training reviews the last REPLAY_WINDOW_CYCLES cycles of data (not just the
# latest one): more sample reuse, more gradient steps per cycle, less
# forgetting. PRUNE_OLD_DATA deletes data older than the window (disk bound).
REPLAY_WINDOW_CYCLES = 6
PRUNE_OLD_DATA = True
# Data leaving the window is archived compressed (ARCHIVE_DIR, ordinary .npz
# files) instead of deleted.
ARCHIVE_DATA = os.environ.get("CONDUCTOR_ARCHIVE_DATA", "1").lower() in ("1", "true", "yes")
# The archive runs in a separate low-priority process started right after
# training, alongside the arena; the next prune and the end of the run wait
# for it. 0 = archive inline.
ARCHIVE_BACKGROUND = os.environ.get("CONDUCTOR_ARCHIVE_BACKGROUND", "1").lower() in ("1", "true", "yes")
# Early archive: a cycle's data files are archived and removed right after
# its training, whose cache holds the same data; the window keeps the caches.
# The resign floors stay in the folder for the thresholds of the next cycles.
ARCHIVE_EARLY = os.environ.get("CONDUCTOR_ARCHIVE_EARLY", "1").lower() in ("1", "true", "yes")
# Before each training: the value error of the current candidate on the
# positions just played (new to it) and on its training window (seen), with a
# material count as reference (value_check.py). A large gap, or a new-position
# error above the material count's, means the value head remembers games.
VALUE_CHECK = os.environ.get("CONDUCTOR_VALUE_CHECK", "1").lower() in ("1", "true", "yes")

# --- Learning-rate schedule over the run ---
# LR_BASE for LR_HOLD_CYCLES cycles (default: the warmup cycles), then cosine
# decay down to LR_FLOOR by LR_DECAY_END_CYCLE (default: the last cycle),
# constant after that.
LR_BASE = 1e-3
LR_FLOOR = 5e-5
LR_HOLD_CYCLES = int(os.environ.get("CONDUCTOR_LR_HOLD_CYCLES", str(PROMOTE_WARMUP_CYCLES)))
LR_DECAY_END_CYCLE = int(os.environ.get("CONDUCTOR_LR_DECAY_END_CYCLE", str(CYCLES)))

# --- Anchored evaluation (evaluate_anchors.py) ---
# The champion's strength against fixed anchors (the cycle-1 heuristic = Elo
# 0, plus the frozen checkpoints in the registry), every ANCHOR_EVAL_EVERY
# cycles. Separate from the arena, which decides the promotion.
ANCHOR_EVAL_EVERY = 10       # how often to measure the anchored ELO, in cycles (0 = never)
ANCHOR_EVAL_GAMES = 60       # games per anchor
# The champion on Stockfish's scale (stockfish_ladder.py) every LADDER_EVERY
# cycles (0 = never), at the UCI_Elo levels LADDER_LEVELS with LADDER_GAMES
# games each. Details in saved_games_pgn/ladder/cN, one row per measure in
# saved_games_pgn/ladder.csv. A ladder that fails or runs past
# LADDER_TIMEOUT_S is stopped and logged, and the run goes on; a resumed
# cycle does not measure again.
LADDER_EVERY = int(os.environ.get("CONDUCTOR_LADDER_EVERY", "0"))
LADDER_LEVELS = os.environ.get("CONDUCTOR_LADDER_LEVELS", "1400,1700,2000,2300,2600,2900,3190")
LADDER_GAMES = int(os.environ.get("CONDUCTOR_LADDER_GAMES", "100"))
LADDER_TIMEOUT_S = float(os.environ.get("CONDUCTOR_LADDER_TIMEOUT_S", "14400"))
LADDER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stockfish_ladder.py")
LADDER_CSV = os.path.join(OUT_DIR, "ladder.csv")
# CONDUCTOR_LADDER_SCHEDULE replaces LADDER_EVERY with growing steps,
# "10:50,20:150,30:300,50" = every 10 cycles up to 50, every 20 up to 150,
# every 30 up to 300, then every 50 (10..50, 70..150, 180..300, 350, 400...).
# CONDUCTOR_LADDER_NEAREST=k plays only the k levels of LADDER_LEVELS nearest
# the last rating in LADDER_CSV (the lowest k before the first one).
LADDER_SCHEDULE = os.environ.get("CONDUCTOR_LADDER_SCHEDULE", "")
LADDER_NEAREST = int(os.environ.get("CONDUCTOR_LADDER_NEAREST", "0"))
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

# Samples kept per game: every position a game can record (one per ply up to
# MAX_PLIES, plus the SYZYGY_RESCORE_PLIES + 1 endgame samples of the DTZ
# line).
MAX_SAMPLES_PER_GAME = MAX_PLIES + SYZYGY_RESCORE_PLIES + 1

# --- PGN export of the played games ---
# Off by default: training consumes the .npz, so the PGNs only serve to
# inspect what the engine actually plays. Useful on a short run or a
# diagnostic cycle, heavy at EXPLORE_GAMES=1000 per cycle.
SAVE_PGN = os.environ.get("CONDUCTOR_SAVE_PGN", "").lower() in ("1", "true", "yes")

# Per-phase SearchConfig
CFG_EXPLORE = dict(
    n_simulations=400, c_puct=1.5, max_depth=64, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.30, root_dirichlet_eps=0.25,
    early_stop_enabled=True, early_stop_check_every=15, early_stop_min_visits=50,
    early_stop_best_ratio=0.75, repeat_penalty_at_root=0.15,
)
# The explore search alone (CONDUCTOR_EXPLORE_PW_C, _C_PUCT, _PW_ALPHA); the
# arena and the anchors keep their own.
for _key, _var in (("pw_c", "CONDUCTOR_EXPLORE_PW_C"), ("c_puct", "CONDUCTOR_EXPLORE_C_PUCT"),
                   ("pw_alpha", "CONDUCTOR_EXPLORE_PW_ALPHA")):
    if os.environ.get(_var):
        CFG_EXPLORE[_key] = float(os.environ[_var])
# A repeated position is a draw inside the explore search (the engine's
# --repetition-draw). Explore only.
if os.environ.get("CONDUCTOR_REPETITION_DRAW", "").lower() in ("1", "true", "yes"):
    CFG_EXPLORE["repetition_draw"] = True
# Explore simulations by cycle, e.g. "1:400,501:600,801:800": 400 from cycle
# 1, 600 from 501, 800 from 801. Empty: CFG_EXPLORE's throughout. The arena,
# the anchors and the Stockfish ladder keep their own search.
EXPLORE_SIMS_SCHEDULE = os.environ.get("CONDUCTOR_EXPLORE_SIMS_SCHEDULE", "")
CFG_ARENA = dict(
    n_simulations=600, c_puct=1.1, max_depth=48, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.08, root_dirichlet_eps=0.0,
    early_stop_enabled=True, early_stop_check_every=12, early_stop_min_visits=48,
    early_stop_best_ratio=0.7, repeat_penalty_at_root=0.10,
)
# The arena's search, for the guard and the anchored evaluation alike
# (evaluate_anchors.py reads the same variables). Unset: the search above. In
# arena mode the engine searches with explore on, so policy_temperature 1.0
# draws every move after the opening plies from the visits, and 0 plays the
# most visited one.
ARENA_SEARCH_ENV = (("policy_temperature", "CONDUCTOR_ARENA_TEMPERATURE", float),
                    ("pw_c", "CONDUCTOR_ARENA_PW_C", float),
                    ("c_puct", "CONDUCTOR_ARENA_C_PUCT", float),
                    ("max_depth", "CONDUCTOR_ARENA_MAX_DEPTH", int))
for _key, _var, _type in ARENA_SEARCH_ENV:
    if os.environ.get(_var):
        CFG_ARENA[_key] = _type(os.environ[_var])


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


def run_logged(args, timeout_s: float = 0.0):
    """Runs a subprocess, streaming its stdout/stderr INTO the log (file +
    console), line by line in real time. This way the C++ binary's output
    (EXPLORE/ARENA progress) also ends up in the log file, not just the
    console. check=True: raises if the process fails. timeout_s > 0: a
    process still running after it is stopped (SIGTERM, then SIGKILL), which
    raises as a death by signal."""
    log.info("[exec] " + " ".join(str(x) for x in args))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    lines = []

    def reader():
        for line in proc.stdout:
            lines.append(line.rstrip())
            log.info(lines[-1])

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        proc.wait(timeout=timeout_s if timeout_s > 0 else None)
    except subprocess.TimeoutExpired:
        log.warning(f"[conductor] the engine is still running after {timeout_s / 60:.0f} min: stopping it")
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    t.join(timeout=60)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args)
    return lines


# Engine phases that run far past their usual time are stopped and, like a
# crash, retried once (run_engine). The limit is ENGINE_TIMEOUT_FACTOR times
# the longest successful run of the same phase in this conductor, never under
# ENGINE_TIMEOUT_MIN_S, and ENGINE_TIMEOUT_FIRST_S before any success. The
# engine also stops itself after PLAZ_INFER_STALL_S without answers. 0 = no
# limit.
ENGINE_TIMEOUT_FACTOR = float(os.environ.get("CONDUCTOR_ENGINE_TIMEOUT_FACTOR", "3"))
ENGINE_TIMEOUT_MIN_S = float(os.environ.get("CONDUCTOR_ENGINE_TIMEOUT_MIN_S", "3600"))
ENGINE_TIMEOUT_FIRST_S = float(os.environ.get("CONDUCTOR_ENGINE_TIMEOUT_FIRST_S", "7200"))
_engine_longest_s = {}


def engine_timeout(phase: str) -> float:
    if ENGINE_TIMEOUT_FACTOR <= 0:
        return 0.0
    longest = _engine_longest_s.get(phase.split()[0])
    if longest is None:
        return ENGINE_TIMEOUT_FIRST_S
    return max(ENGINE_TIMEOUT_MIN_S, ENGINE_TIMEOUT_FACTOR * longest)


def run_engine(args, phase: str):
    """run_logged, retried once if the engine dies of a signal (a crash). A
    normal non-zero exit status (bad arguments, missing file) is not retried.
    The retry rewrites the same output files."""
    kind = phase.split()[0]

    def timed(run_args):
        t0 = time.time()
        lines = run_logged(run_args, engine_timeout(phase))
        _engine_longest_s[kind] = max(_engine_longest_s.get(kind, 0.0), time.time() - t0)
        return lines

    try:
        return timed(args)
    except subprocess.CalledProcessError as e:
        if e.returncode >= 0:
            raise
        log.info(f"[conductor] {phase}: the engine died with signal {-e.returncode}; retrying once")
        return timed(args)


def _resign_calibration_path() -> str:
    return os.path.join(STATE_DIR, "resign_calibration.json")


def load_resign_calibration() -> dict:
    try:
        with open(_resign_calibration_path(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def resign_suspended(cycle: int) -> bool:
    """True if the previous cycle's calibration games measured too many false
    resignations (see RESIGN_DISABLE_PROB / RESIGN_FP_MAX)."""
    prev = load_resign_calibration().get(str(cycle - 1))
    if RESIGN_FP_MAX <= 0 or not prev or prev["would_resign"] == 0:
        return False
    return prev["false_resign"] / prev["would_resign"] > RESIGN_FP_MAX


def wilson_upper(k: int, n: int, z: float) -> float:
    """One-sided upper confidence bound (Wilson score) of a proportion k/n;
    z = 0 gives k/n itself."""
    if n == 0:
        return 1.0
    p = k / n
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + half) / den


RESIGN_NEVER = -1.0  # no network value is below it: nobody resigns


def choose_resign_threshold(samples, target=None, min_would=None, z=None, lo=-0.99, hi=-0.50, step=0.01):
    """Highest threshold t in [lo, hi] such that, among the calibration-game
    sides whose resign floor is below t (they would have resigned at t), at
    least min_would are counted and the upper confidence bound (z, see
    wilson_upper) of the fraction that did not go on to lose is within
    target. RESIGN_NEVER when no threshold qualifies. samples:
    (resign_floor, lost) pairs."""
    target = RESIGN_TARGET_FP if target is None else target
    min_would = RESIGN_MIN_WOULD if min_would is None else min_would
    z = RESIGN_CONFIDENCE_Z if z is None else z
    best = RESIGN_NEVER
    for i in range(int(round((hi - lo) / step)) + 1):
        t = round(lo + i * step, 4)
        would = [lost for floor, lost in samples if floor < t]
        if len(would) >= min_would and wilson_upper(len(would) - sum(would), len(would), z) <= target:
            best = t
    return best


def resign_floors_path(cycle: int) -> str:
    return os.path.join(DATA_DIR, f"cycle_{cycle}", f"resign_floors_c{cycle}.txt")


def pooled_resign_floors(cycle: int) -> tuple:
    """Floors of cycle and of the RESIGN_POOL_CYCLES - 1 before it, with the
    cycles that had a file."""
    samples, used = [], []
    for c in range(max(1, cycle - RESIGN_POOL_CYCLES + 1), cycle + 1):
        s = load_resign_floors(resign_floors_path(c))
        if s:
            samples += s
            used.append(c)
    return samples, used


def load_resign_floors(path: str) -> list:
    """(resign_floor, lost) pairs written by the engine for the calibration
    games of a cycle (resign_floors_c<cycle>.txt); [] if absent."""
    samples = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    floor, lost = line.split()
                    samples.append((float(floor), int(lost)))
    except OSError:
        pass
    return samples


def resign_value_for(cycle: int) -> float:
    """Resignation threshold of cycle: the adaptive one chosen after cycle-1
    when enabled and available, RESIGN_VALUE otherwise."""
    if RESIGN_ADAPTIVE:
        t = load_resign_calibration().get(str(cycle - 1), {}).get("next_threshold")
        if t is not None:
            return float(t)
    return RESIGN_VALUE


def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())  # the data before the name: after a power cut a renamed
                              # file could otherwise be empty
    os.replace(tmp, path)  # atomic: run-state is never left truncated
    data_archive.fsync_path(os.path.dirname(os.path.abspath(path)))


def load_run_state() -> dict:
    if os.path.exists(RUN_STATE):
        try:
            with open(RUN_STATE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"last_completed_cycle": 0}


def save_run_state(last_completed_cycle: int):
    os.sync()  # everything the cycle wrote is on disk before it counts as completed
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
    # Everything the phase wrote (the engine's data files, the weights, the
    # training cache) is on disk before the phase counts as done: a resumed
    # cycle skips it, so it must not find its outputs empty.
    os.sync()
    _atomic_write_json(_cycle_state_path(n), st)


def append_cycle_summary(row: dict):
    header = ["timestamp", "cycle", "backend", "dur_min", "explore_games",
              "arena_wa", "arena_draws", "arena_wl", "promote",
              "anchored_elo", "anchored_elo_lo", "anchored_elo_hi",
              "value_err_new", "value_err_seen", "material_err_new"]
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
    decay down to DIRI_DECAY_END, constant after that."""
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


def parse_schedule(text: str) -> list:
    """"1:400,501:600" -> [(1, 400), (501, 600)], sorted by cycle."""
    out = []
    for item in filter(None, (x.strip() for x in text.split(","))):
        c, _, v = item.partition(":")
        try:
            c, v = int(c), int(v)
        except ValueError:
            raise SystemExit(f"bad schedule item {item!r} in {text!r}: expected cycle:value")
        if c < 1 or v < 1:
            raise SystemExit(f"bad schedule item {item!r} in {text!r}: cycle and value from 1")
        out.append((c, v))
    return sorted(out)


parse_schedule(EXPLORE_SIMS_SCHEDULE)  # a mistyped schedule stops the conductor at start


def explore_sims_for(cycle: int) -> int:
    """Explore simulations of cycle under EXPLORE_SIMS_SCHEDULE (CFG_EXPLORE's
    before its first entry)."""
    sims = CFG_EXPLORE["n_simulations"]
    for c, v in parse_schedule(EXPLORE_SIMS_SCHEDULE):
        if cycle >= c:
            sims = v
    return sims


def explore_parts(n_games: int) -> list:
    """The explore engine runs of a cycle: n_games split as evenly as possible
    in runs of at most EXPLORE_CHUNK_GAMES (one run when 0)."""
    if EXPLORE_CHUNK_GAMES <= 0 or n_games <= EXPLORE_CHUNK_GAMES:
        return [n_games]
    k = -(-n_games // EXPLORE_CHUNK_GAMES)
    return [n_games // k + (1 if i < n_games % k else 0) for i in range(k)]


_EXPLORE_THREAD_FILE = re.compile(r"^(dataset_explore|games_explore)_thread(\d+)_c(\d+)\.(npz|pgn)$")


def label_explore_part(out_dir: str, cycle: int, part) -> list:
    """Gives the files one explore engine run wrote (a data file and a PGN per
    thread, the resign floors) the suffix _p<part>, so that the next run of
    the cycle does not overwrite them; part None (a single run) leaves the
    names as they are. Returns the run's PGN files, by thread."""
    pgns = []
    for name in os.listdir(out_dir):
        m = _EXPLORE_THREAD_FILE.match(name)
        if not m or int(m[3]) != cycle:
            continue
        p = os.path.join(out_dir, name)
        if part is not None:
            q = os.path.join(out_dir, f"{m[1]}_thread{m[2]}_c{cycle}_p{part}.{m[4]}")
            os.replace(p, q)
            p = q
        if m[4] == "pgn":
            pgns.append((int(m[2]), p))
    floors = resign_floors_path(cycle)
    if part is not None and os.path.exists(floors):
        os.replace(floors, floors[:-len(".txt")] + f"_p{part}.txt")
    return [p for _, p in sorted(pgns)]


def merge_part_floors(out_dir: str, cycle: int) -> None:
    """The cycle's resign-floors file (what the adaptive threshold reads) from
    the files of its parts, which are then removed."""
    pat = re.compile(rf"^resign_floors_c{cycle}_p(\d+)\.txt$")
    parts = sorted((int(m[1]), f) for f in os.listdir(out_dir) if (m := pat.match(f)))
    if not parts:
        return
    lines = []
    for _, f in parts:
        with open(os.path.join(out_dir, f), encoding="utf-8") as fh:
            lines += [ln if ln.endswith("\n") else ln + "\n" for ln in fh if ln.strip() and not ln.startswith("#")]
    dest = resign_floors_path(cycle)
    with open(dest + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("# resign_floor lost (one line per side of each calibration game)\n")
        fh.writelines(lines)
    os.replace(dest + ".tmp", dest)
    for _, f in parts:
        os.remove(os.path.join(out_dir, f))


def combine_part_lines(lines: list, cycle: int) -> list:
    """The engine lines of a cycle played in parts, with one RESIGN-CHECK line
    holding the parts' counts summed (the calibration reads it once); the
    summed EXPLORE counts are logged as EXPLORE-TOTAL."""
    out, check, seen, totals = [], [0, 0, 0], False, {}
    for line in lines:
        m = re.search(r"RESIGN-CHECK cycle=\d+ games=(\d+) would_resign=(\d+) false_resign=(\d+)", line)
        if m:
            check = [a + int(b) for a, b in zip(check, m.groups())]
            seen = True
            continue
        m = re.search(r"\[selfplay_engine\] EXPLORE cycle=\d+ (.*)", line)
        if m:
            for key, val in re.findall(r"(\w+)=(\d+)", m[1]):
                totals[key] = totals.get(key, 0) + int(val)
        out.append(line)
    if totals:
        log.info(f"[conductor] EXPLORE-TOTAL cycle={cycle} " + " ".join(f"{k}={v}" for k, v in totals.items()))
    if seen:
        out.append(f"[selfplay_engine] RESIGN-CHECK cycle={cycle} games={check[0]} "
                   f"would_resign={check[1]} false_resign={check[2]}")
    return out


def collect_pgns(parts: list, dest: str) -> int:
    """Joins the PGN files of parts ([(first game, [files])], in order) into
    one gzip file at dest, each part's Round numbers shifted by its first game
    so that they run on, and removes them. Written under a temporary name and
    renamed. Returns the number of games (0, and no file, when there are
    none)."""
    files = [f for _, fs in parts for f in fs]
    if not files:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    n = 0
    with gzip.open(dest + ".part", "wt", encoding="utf-8") as out:
        for first, fs in parts:
            for f in fs:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
                if first:
                    text = re.sub(r'\[Round "(\d+)"\]', lambda m: f'[Round "{int(m[1]) + first}"]', text)
                n += text.count("[Event ")
                out.write(text if text.endswith("\n") else text + "\n")
    data_archive.fsync_path(dest + ".part")
    os.replace(dest + ".part", dest)
    for f in files:
        os.remove(f)
    return n


def run_explore(cycle: int, n_games: int, n_threads: int, backend: str, weights_jit: str) -> str:
    out_dir = os.path.join(DATA_DIR, f"cycle_{cycle}")
    os.makedirs(out_dir, exist_ok=True)

    use_net_explore = backend == "libtorch"
    alpha, eps = explore_dirichlet_schedule(cycle)
    cfg = dict(CFG_EXPLORE)
    cfg["root_dirichlet_alpha"] = alpha
    cfg["root_dirichlet_eps"] = eps
    if EXPLORE_SIMS_SCHEDULE:
        cfg["n_simulations"] = explore_sims_for(cycle)

    resign_enable = cycle > 6  # (phase != EXPLORE) or (cycle>6); here phase==EXPLORE always
    resign_value = resign_value_for(cycle)
    adaptive = RESIGN_ADAPTIVE and load_resign_calibration().get(str(cycle - 1), {}).get("next_threshold") is not None
    # Calibration games (see RESIGN_DISABLE_PROB): all of them if the last
    # measurement found too many false resignations — only while there is no
    # adaptive threshold to use instead.
    suspended = resign_enable and not adaptive and resign_suspended(cycle)
    resign_disable_prob = 1.0 if suspended else RESIGN_DISABLE_PROB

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
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(resign_value),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY), "--resign-source", RESIGN_SOURCE,
        "--resign-disable-prob", str(resign_disable_prob),
        "--draw-penalty", str(get_draw_penalty(cycle)),
        "--policy-smooth-eps", str(POLICY_SMOOTH_EPS), "--policy-eps", str(EXPLORE_POLICY_EPS),
        "--max-samples-per-game", str(MAX_SAMPLES_PER_GAME),
        "--skip-late-shuffle-threshold", str(SKIP_LATE_SHUFFLE_THRESHOLD),
        "--temp-zero-after-ply", str(TEMP_ZERO_AFTER_PLY),
    ] + search_config_flags(cfg)

    if SAVE_PGN:
        args += ["--save-pgn", "true"]
    if UNDERPROMOTION:
        args += ["--underpromotion", "true"]
    if BOOK_FILE:
        args += ["--book-file", BOOK_FILE]
    if BOOK_MIN_PLIES >= 0:
        args += ["--book-min-plies", str(BOOK_MIN_PLIES)]

    if use_net_explore:
        args += ["--weights-jit", weights_jit, "--device", "cuda", "--fp16", "true",
                 "--flush-us", str(EXPLORE_FLUSH_US)]

    # Syzygy tablebase adjudication (if configured and the binary is built
    # with WITH_SYZYGY). Passes the tables folder; the engine loads whatever
    # it finds and adjudicates endgames with <= N pieces. Empty = disabled.
    if SYZYGY_PATH:
        args += ["--syzygy-path", SYZYGY_PATH]
        # Part 2: policy rescoring with DTZ (explore only: generates data).
        if SYZYGY_RESCORE:
            args += ["--syzygy-rescore", "true", "--syzygy-rescore-plies", str(SYZYGY_RESCORE_PLIES)]

    parts = explore_parts(n_games)
    log.info(f"[conductor] EXPLORE cycle={cycle} backend={backend} games={n_games} threads={n_threads}"
             + (" resign=SUSPENDED (false resignations last cycle)" if suspended else "")
             + (f" resign_value={resign_value:.2f} (adaptive)" if adaptive else "")
             + f" sims={cfg['n_simulations']}"
             + (f" parts={'+'.join(map(str, parts))}" if len(parts) > 1 else ""))
    lines, pgn_parts, first = [], [], 0
    base_seed = BASE_SEED + (cycle - 1) * 100000
    for k, games in enumerate(parts):
        part = list(args)
        part[part.index("--n-games") + 1] = str(games)
        # the engine seeds game g with base + g * 1000003: shifting the base by
        # the games of the parts before keeps each game's seed of a single run
        part[part.index("--base-seed") + 1] = str(base_seed + first * 1000003)
        if len(parts) > 1:
            log.info(f"[conductor] EXPLORE cycle={cycle} part {k + 1}/{len(parts)}: "
                     f"games {first}..{first + games - 1}")
        lines += run_engine(part, f"EXPLORE cycle={cycle}")
        pgn_parts.append((first, label_explore_part(out_dir, cycle, k if len(parts) > 1 else None)))
        first += games
    if len(parts) > 1:
        merge_part_floors(out_dir, cycle)
        lines = combine_part_lines(lines, cycle)
    saved = collect_pgns(pgn_parts, os.path.join(GAMES_DIR, f"explore_c{cycle}.pgn.gz"))
    if saved:
        log.info(f"[conductor] cycle {cycle}: {saved} explore games saved in games/explore_c{cycle}.pgn.gz")
    for line in lines:
        m = re.search(r"RESIGN-CHECK cycle=\d+ games=(\d+) would_resign=(\d+) false_resign=(\d+)", line)
        if m:
            games, would, false = (int(x) for x in m.groups())
            calib = load_resign_calibration()
            entry = dict(games=games, would_resign=would, false_resign=false, suspended=suspended,
                         threshold=resign_value)
            floors, used = pooled_resign_floors(cycle)
            if RESIGN_ADAPTIVE and floors and cycle in used:
                nt = choose_resign_threshold(floors)
                at = [lost for floor, lost in floors if floor < nt]
                k = len(at) - sum(at)
                entry["next_threshold"] = nt
                entry["pooled_cycles"] = used
                at99 = [lost for floor, lost in floors if floor < -0.99]
                k99 = len(at99) - sum(at99)
                why = (f"{k}/{len(at)} false would-be resignations there, upper bound "
                       f"{wilson_upper(k, len(at), RESIGN_CONFIDENCE_Z):.1%}" if nt > RESIGN_NEVER else
                       f"no resignation: no threshold within {RESIGN_TARGET_FP:.0%}; at -0.99 "
                       f"{k99}/{len(at99)} false, upper bound {wilson_upper(k99, len(at99), RESIGN_CONFIDENCE_Z):.1%}")
                log.info(f"[conductor] resign threshold for cycle {cycle + 1}: {nt:.2f} ({why}; "
                         f"{len(floors)} calibration sides from cycles {used[0]}-{used[-1]})")
            calib[str(cycle)] = entry
            _atomic_write_json(_resign_calibration_path(), calib)
            log.info(f"[conductor] resign calibration c{cycle}: {false}/{would} false resignations "
                     f"in {games} calibration games at {resign_value:.2f}"
                     + (" (resign suspended this cycle)" if suspended else ""))
    return out_dir


def run_arena(cycle: int, n_games: int, n_threads: int, backend: str,
              weights_jit_a: str, weights_jit_b: str, block: int = 0) -> dict:
    """One arena engine run. block > 0: a further block of a sequential
    arena (its own seed and result file)."""
    suffix = f"_b{block}" if block else ""
    sprt_out = os.path.join(OUT_DIR, f"arena_result_c{cycle}{suffix}.json")
    args = [
        ENGINE_EXE, "--mode", "arena", "--cycle", str(cycle),
        "--n-games", str(n_games), "--n-threads", str(n_threads),
        "--backend", backend, "--sprt-out", sprt_out,
        "--base-seed", str(BASE_SEED + cycle * 999983 + block * 7919),
        "--arena-reuse-tree", "true" if ARENA_REUSE_TREE else "false",
        "--max-plies", str(ARENA_MAX_PLIES), "--open-policy-plies", str(OPEN_POLICY_PLIES_ARENA),
        "--quickdraw-halfmoves", str(ARENA_QUICKDRAW_HALFMOVES),
        "--resign-enable", "true",
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(resign_value_for(cycle)),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY), "--resign-source", RESIGN_SOURCE,
    ] + search_config_flags(CFG_ARENA) + search_config_flags(CFG_ARENA, prefix="opp-")

    if SAVE_PGN:
        args += ["--save-pgn", "true", "--out-dir", OUT_DIR]
    if UNDERPROMOTION:
        args += ["--underpromotion", "true"]

    if backend == "libtorch":
        args += ["--weights-jit", weights_jit_a, "--weights-jit-opponent", weights_jit_b,
                  "--device", "cuda", "--fp16", "true", "--flush-us", str(ARENA_FLUSH_US)]

    # Tablebase adjudication in the arena too (SPRT): exact endgames + shorter
    # games, consistent with explore.
    if SYZYGY_PATH:
        args += ["--syzygy-path", SYZYGY_PATH]

    log.info(f"[conductor] ARENA cycle={cycle}{' block ' + str(block + 1) if block else ''} "
             f"backend={backend} games={n_games} threads={n_threads}")
    run_engine(args, f"ARENA cycle={cycle}")
    if SAVE_PGN:
        pat = re.compile(rf"^games_arena_thread(\d+)_c{cycle}\.pgn$")
        pgns = sorted((int(m[1]), os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR) if (m := pat.match(f)))
        collect_pgns([(0, [p for _, p in pgns])], os.path.join(GAMES_DIR, f"arena_c{cycle}{suffix}.pgn.gz"))
    with open(sprt_out) as f:
        return json.load(f)


def run_arena_sequential(cycle: int, n_threads: int, backend: str,
                         weights_jit_a: str, weights_jit_b: str) -> dict:
    """Post-warmup arena: blocks of ARENA_BLOCK_GAMES until the SPRT on all
    the games so far decides, or ARENA_MAX_GAMES. Returns the summed result,
    with the number of blocks and the final SPRT state."""
    total = dict(wins_a=0, wins_b=0, draws=0)
    block, out = 0, {}
    while True:
        r = run_arena(cycle, ARENA_BLOCK_GAMES, n_threads, backend, weights_jit_a, weights_jit_b, block)
        for k in total:
            total[k] += int(r[k])
        block += 1
        n = sum(total.values())
        sprt = sprt_decision(total["wins_a"], total["draws"], total["wins_b"])
        if block > 1 or sprt == "continue":
            log.info(f"[conductor] ARENA cycle={cycle} after block {block}: {total} "
                     f"score={(total['wins_a'] + 0.5 * total['draws']) / max(1, n):.3f} sprt={sprt}")
        if sprt != "continue" or n + ARENA_BLOCK_GAMES > ARENA_MAX_GAMES:
            out = dict(r)
            out.update(total)
            out.update(blocks=block, sprt=sprt)
            return out


def play_gate_arena(cycle: int, n_threads: int, backend: str,
                    weights_jit_a: str, weights_jit_b: str) -> dict:
    """The arena that decides the promotion: a fixed one during warmup and
    with the guard, the sequential one otherwise."""
    if cycle <= PROMOTE_WARMUP_CYCLES:
        return run_arena(cycle, ARENA_GAMES, n_threads, backend,
                         weights_jit_a=weights_jit_a, weights_jit_b=weights_jit_b)
    if GATE == "guard":
        return run_arena(cycle, GUARD_GAMES, n_threads, backend,
                         weights_jit_a=weights_jit_a, weights_jit_b=weights_jit_b)
    return run_arena_sequential(cycle, n_threads, backend, weights_jit_a, weights_jit_b)


def arena_promotes(cycle: int, result: dict):
    """(promote, score, sprt) for an arena result. Warmup: the score floor.
    After it: the guard's floor (CONDUCTOR_GATE=guard), or else the SPRT's
    accept, or PROMOTE_MIN_SCORE when it is undecided."""
    n = result["wins_a"] + result["draws"] + result["wins_b"]
    score = (result["wins_a"] + 0.5 * result["draws"]) / n if n else 0.0
    sprt = sprt_decision(result["wins_a"], result["draws"], result["wins_b"])
    if cycle <= PROMOTE_WARMUP_CYCLES:
        return score >= WARMUP_MIN_SCORE, score, sprt
    if GATE == "guard":
        return score >= GUARD_MIN_SCORE, score, sprt
    return sprt == "accept" or (sprt == "continue" and score >= PROMOTE_MIN_SCORE), score, sprt


def parse_ladder_schedule(text: str) -> list:
    """"10:50,20:150,50" -> [(10, 50), (20, 150), (50, None)] (see
    LADDER_SCHEDULE); stops on a malformed one."""
    out = []
    items = [x.strip() for x in text.split(",") if x.strip()]
    for i, item in enumerate(items):
        step, _, until = item.partition(":")
        try:
            s, u = int(step), (int(until) if until else None)
        except ValueError:
            raise SystemExit(f"bad ladder schedule item {item!r} in {text!r}")
        last_until = out[-1][1] if out else 0
        if s < 1 or (u is None and i != len(items) - 1) or (u is not None and u <= last_until):
            raise SystemExit(f"bad ladder schedule {text!r}: steps from 1, growing limits, "
                             f"only the last item without one")
        out.append((s, u))
    return out


def ladder_scheduled(cycle: int, schedule: str) -> bool:
    """Whether schedule (see LADDER_SCHEDULE) has a measure at cycle."""
    start = 0
    for step, until in parse_ladder_schedule(schedule):
        if until is None or cycle <= until:
            return cycle > start and (cycle - start) % step == 0
        start = until
    return False


parse_ladder_schedule(LADDER_SCHEDULE)  # a mistyped schedule stops the conductor at start


def ladder_due(cycle: int, cyst: dict) -> bool:
    """Whether this cycle measures the champion on the Stockfish scale (not
    again when a resumed cycle already did)."""
    if "ladder" in cyst:
        return False
    if LADDER_SCHEDULE:
        return ladder_scheduled(cycle, LADDER_SCHEDULE)
    return bool(LADDER_EVERY) and cycle % LADDER_EVERY == 0


def ladder_levels() -> list:
    """The levels to play: all of LADDER_LEVELS, or the LADDER_NEAREST nearest
    the last rating in LADDER_CSV (the lowest ones before the first)."""
    grid = sorted(int(x) for x in LADDER_LEVELS.split(","))
    if LADDER_NEAREST <= 0 or LADDER_NEAREST >= len(grid):
        return grid
    last = None
    try:
        with open(LADDER_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        last = float(rows[-1]["rating"]) if rows else None
    except (OSError, ValueError, KeyError):
        pass
    if last is None:
        return grid[:LADDER_NEAREST]
    return sorted(sorted(grid, key=lambda lv: (abs(lv - last), lv))[:LADDER_NEAREST])


def run_ladder(cycle: int, champion_jit: str):
    """The champion's rating on the Stockfish scale: {rating, rating_low,
    rating_high, scores}, also appended to LADDER_CSV; None when the ladder
    failed or ran past LADDER_TIMEOUT_S (logged: the run goes on without its
    external measure)."""
    out = os.path.abspath(os.path.join(OUT_DIR, "ladder", f"c{cycle}"))
    os.makedirs(out, exist_ok=True)
    levels = ",".join(str(lv) for lv in ladder_levels())
    args = [sys.executable, LADDER_SCRIPT, champion_jit, "--levels", levels,
            "--games", str(LADDER_GAMES), "--out", out, "--label", f"champion at cycle {cycle}"]
    log.info(f"[conductor] LADDER cycle={cycle} levels={levels} games={LADDER_GAMES} out={out}")
    t0 = time.time()
    try:
        with open(os.path.join(out, "ladder.log"), "w") as f:
            # its own session, so a timeout stops the engine and Stockfish too
            p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=LADDER_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                raise
        if rc != 0:
            raise RuntimeError(f"exit code {rc}")
        with open(os.path.join(out, "summary.json")) as f:
            s = json.load(f)
        info = dict(rating=s["rating"], rating_low=s["rating_low"], rating_high=s["rating_high"],
                    scores=";".join(f"{lv['level']}:{lv['score']:.3f}" for lv in s["levels"]))
    except Exception as e:  # the run must not stop for its external measure
        log.warning(f"[conductor] LADDER cycle={cycle} failed ({type(e).__name__}: {e}); "
                    f"see {out}/ladder.log. The run goes on.")
        return None
    new = not os.path.exists(LADDER_CSV)
    with open(LADDER_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "cycle", "rating", "rating_low", "rating_high", "scores", "minutes"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cycle, info["rating"], info["rating_low"],
                    info["rating_high"], info["scores"], round((time.time() - t0) / 60, 1)])
    log.info(f"[conductor] LADDER cycle={cycle}: rating {info['rating']} "
             f"[{info['rating_low']}..{info['rating_high']}] ({info['scores']})")
    return info


def _resume_start_cycle() -> int:
    """Cycle to (re)start from. Source of truth: run_state.json. Without it,
    a best-effort bootstrap from the training checkpoint: if it exists at
    cycle K, training up to K is done, so the run resumes from K with explore
    and train marked complete (only arena/anchor remain)."""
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
    """.npz files from the last REPLAY_WINDOW_CYCLES cycles (replay window),
    or the training cache manifest of a cycle whose data files were archived
    early. Returns (file_list, oldest_included_cycle)."""
    lo = max(1, cycle - REPLAY_WINDOW_CYCLES + 1)
    files = []
    for c in range(lo, cycle + 1):
        d = os.path.join(DATA_DIR, f"cycle_{c}")
        if os.path.isdir(d):
            npz = []
            for root, _, fs in os.walk(d):
                npz += [os.path.join(root, f) for f in fs if f.endswith(".npz")]
            manifest = os.path.join(d, "train_cache_files.json")
            files += npz if npz or not os.path.exists(manifest) else [manifest]
    return files, lo


_archive_job = None  # (process, report file) of the background archive, if one was started


def wait_archive_job():
    """Waits for the background archive started by prune_old_data, if any,
    and copies its report into the log."""
    global _archive_job
    if _archive_job is None:
        return
    proc, report_path = _archive_job
    rc = proc.wait()
    _archive_job = None
    try:
        with open(report_path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    for line in lines:
        (log.warning if "failed" in line else log.info)(f"[conductor] {line}")
    if rc != 0:
        log.warning(f"[conductor] background archive exited with {rc}: its failed folders are kept")


def value_check_cycle(cycle: int):
    """value_check.check for the candidate of cycle-1 (the current weights):
    the positions of this cycle are new to it, the caches of its training
    window (cycles cycle-REPLAY_WINDOW_CYCLES .. cycle-1) are seen. Returns
    the result, or None; a failure is logged and never stops the run."""
    jit = WEIGHTS_PATH.replace(".pt", "_jit.pt")
    new_dir = os.path.join(DATA_DIR, f"cycle_{cycle}")
    lo = max(1, cycle - REPLAY_WINDOW_CYCLES)
    seen = [os.path.join(DATA_DIR, f"cycle_{c}", "train_cache") for c in range(lo, cycle)
            if train_cache_complete(os.path.join(DATA_DIR, f"cycle_{c}"))]
    if cycle < 2 or not os.path.exists(jit) or not os.path.isdir(new_dir) or not seen:
        return None
    try:
        r = value_check.check(jit, new_dir, seen)
    except Exception as e:
        log.warning(f"[conductor] value check c{cycle} failed: {e}")
        return None
    log.info(f"[conductor] value check c{cycle}, candidate of cycle {cycle - 1}: value error on new positions "
             f"{r['mse_new']:.3f} (material {r['material_new']:.3f}), on its training positions "
             f"{r['mse_seen']:.3f} (material {r['material_seen']:.3f})")
    return r


def prune_old_data(window_lo: int, trained_cycle: int = None):
    """Removes the data folders of cycles older than the current window
    (never used by training again) to bound disk usage. With ARCHIVE_DATA
    they are archived first (data_archive.py), in the background when
    ARCHIVE_BACKGROUND, and a folder whose archive fails is kept and tried
    again at the next prune. With ARCHIVE_EARLY the data files of
    trained_cycle (just trained, so its cache exists) are archived too and
    removed, its cache kept."""
    if not os.path.isdir(DATA_DIR):
        return
    old = []
    for name in sorted(os.listdir(DATA_DIR)):
        if not name.startswith("cycle_"):
            continue
        try:
            c = int(name.split("_")[1])
        except (IndexError, ValueError):
            continue
        if c < window_lo:
            old.append(os.path.join(DATA_DIR, name))
    if not ARCHIVE_DATA:
        for folder in old:
            shutil.rmtree(folder, ignore_errors=True)
        return
    wait_archive_job()  # never two at once (one takes ~12 s, an arena ~6 min)
    old = [f for f in old if os.path.isdir(f)]
    early = []
    if ARCHIVE_EARLY and trained_cycle is not None:
        d = os.path.join(DATA_DIR, f"cycle_{trained_cycle}")
        if os.path.exists(os.path.join(d, "train_cache_files.json")):
            early = [d]
    if not old and not early:
        return
    if not ARCHIVE_BACKGROUND:
        say = lambda s: log.info(f"[conductor] {s}")  # noqa: E731
        data_archive.archive_and_remove(old, ARCHIVE_DIR, report=say)
        data_archive.archive_early(early, ARCHIVE_DIR, report=say)
        return
    global _archive_job
    os.makedirs(STATE_DIR, exist_ok=True)
    report_path = os.path.join(STATE_DIR, "archive_job.txt")
    with open(report_path, "w", encoding="utf-8") as out:
        proc = subprocess.Popen([sys.executable, data_archive.__file__, ARCHIVE_DIR, "--remove"] + old
                                + ["--early"] + early, stdout=out, stderr=subprocess.STDOUT)
    _archive_job = (proc, report_path)
    log.info(f"[conductor] archiving in the background: {', '.join(os.path.basename(f) for f in old + early)}"
             + (" (early: data files only)" if early else ""))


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
    n_threads = THREADS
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

        # --- VALUE CHECK (the current candidate, before it trains on this cycle) ---
        if VALUE_CHECK and "value_check" not in cyst and not cyst.get("train"):
            cyst["value_check"] = value_check_cycle(cycle) or {}
            mark_phase(cycle, "value_check", cyst["value_check"])

        # --- TRAIN (replay window + scheduled LR) ---
        if cyst.get("train"):
            log.info(f"[conductor] cycle {cycle}: TRAIN already completed, skipping.")
        else:
            data_files, window_lo = collect_window_data(cycle)
            lr = lr_for_cycle(cycle)
            log.info(f"[conductor] TRAIN cycle={cycle} window=cycles[{window_lo}..{cycle}] "
                     f"data_files={len(data_files)} lr={lr:.2e}")
            run_training_cycle(data_files, WEIGHTS_PATH, EPOCHS, batch_size=4096,
                                base_lr=lr, device=device, current_cycle=cycle)
            release_training_gpu_memory()
            mark_phase(cycle, "train")
            if PRUNE_OLD_DATA:
                prune_old_data(window_lo, trained_cycle=cycle)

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
                result = play_gate_arena(cycle, n_threads, backend, jit_weights, opponent_jit)
                mark_phase(cycle, "arena", result)
            # WIN-RATE THRESHOLD gating (suited to few arena games on a
            # single GPU). The SPRT is only informational in the log.
            in_warmup = cycle <= PROMOTE_WARMUP_CYCLES
            promote, score, sprt = arena_promotes(cycle, result)
            threshold = GUARD_MIN_SCORE if GATE == "guard" else PROMOTE_MIN_SCORE
            log.info(f"[conductor] ARENA cycle={cycle} -> {result} score={score:.3f} "
                     f"gate={GATE} threshold={threshold} (sprt={sprt}) warmup={in_warmup} "
                     f"(warmup floor {WARMUP_MIN_SCORE}) promote={promote}")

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

            # --- STOCKFISH SCALE of the CHAMPION (every LADDER_EVERY cycles) ---
            if ladder_due(cycle, cyst):
                mark_phase(cycle, "ladder", run_ladder(cycle, os.path.abspath(champ_now)) or {"failed": True})

        # --- COMPLETE cycle: summary + atomic advance of the run-state ---
        dt = time.time() - t0
        append_cycle_summary(dict(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), cycle=cycle, backend=backend,
            dur_min=round(dt / 60, 1), explore_games=EXPLORE_GAMES,
            arena_wa=(result or {}).get("wins_a", ""), arena_draws=(result or {}).get("draws", ""),
            arena_wl=(result or {}).get("wins_b", ""),
            promote=("" if promote is None else int(bool(promote))),
            value_err_new=(cyst.get("value_check") or {}).get("mse_new", ""),
            value_err_seen=(cyst.get("value_check") or {}).get("mse_seen", ""),
            material_err_new=(cyst.get("value_check") or {}).get("material_new", ""),
            **anchored))
        save_run_state(cycle)
        log.info(f"[conductor] Cycle {cycle}/{CYCLES} completed in {dt / 60:.1f} min\n")

    wait_archive_job()  # the last background archive, before the run exits


if __name__ == "__main__":
    main()
