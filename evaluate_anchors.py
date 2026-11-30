# evaluate_anchors.py
# ============================================================
# EVALUATION ANCHORS: the candidate network's strength against anchors of
# fixed strength, as an anchored Elo with a confidence interval, logged to
# CSV, comparable across the whole run. (The conductor's arena plays the
# champion of the moment, a reference that moves at every promotion.)
#
# Three types of anchor (all played by the same C++ ArenaWorker, --mode arena
# with a per-side backend, see main.cpp::run_arena):
#   1. FIXED-CYCLE HEURISTIC (--backend-b heuristic --cycle-b 1): cycle 1's
#      heuristic never changes (HeuristicEvaluator scales the bonuses by
#      0.85^(cycle-1), so at a fixed cycle the strength is frozen). Elo 0 by
#      convention.
#   2. FROZEN CHECKPOINTS (--backend-b libtorch --weights-jit-opponent
#      <checkpoint_jit.pt>): a model from a past cycle, with the anchored Elo
#      measured for it at that cycle.
#   3. MATERIAL (--backend-b material): a weak floor, optional.
#
# The scale is relative to the cycle-1 heuristic; stockfish_ladder.py measures
# the champion against Stockfish.
#
# USAGE (standalone)
# -------------------
#   python evaluate_anchors.py --candidate weights/policy_value_net_jit.pt \
#       --cycle 12 --n-games 100 --device cuda
#   # custom anchors from file:
#   python evaluate_anchors.py --candidate <jit> --cycle 12 --anchors anchors.json
#
# USAGE (from the conductor): evaluate(), every ANCHOR_EVAL_EVERY cycles.
# ============================================================

import argparse
import csv
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from typing import List, Optional

# --- Paths (as in conductor.py; this file does not import torch or train) ---
_HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_EXE = os.path.join(_HERE, "engine_cpp", "build", "selfplay_engine")

OUT_DIR = "./saved_games_pgn"
ELO_CSV = os.path.join(OUT_DIR, "anchor_elo.csv")
BASE_SEED = 42

# Game-rule constants for the arena (SAME values as conductor.py, which
# remains the source of truth: a change there goes here too). These are the
# "playing field" rules, identical for candidate and anchor.
ARENA_MAX_PLIES = 200
OPEN_POLICY_PLIES_ARENA = 6
ARENA_QUICKDRAW_HALFMOVES = 100
RESIGN_AFTER_PLIES = 24
RESIGN_VALUE = -0.90
RESIGN_CONSEC_PLY = 8

# Search config for evaluation: the conductor's CFG_ARENA without root
# Dirichlet noise and with 400 simulations. Both sides always use it.
EVAL_CFG = dict(
    n_simulations=400, c_puct=1.1, max_depth=48, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.0, root_dirichlet_eps=0.0,
    early_stop_enabled=True, early_stop_check_every=12, early_stop_min_visits=48,
    early_stop_best_ratio=0.7, repeat_penalty_at_root=0.10,
)
# The conductor's CONDUCTOR_ARENA_TEMPERATURE / _PW_C / _C_PUCT / _MAX_DEPTH
# apply here too, to both sides (see CFG_ARENA there). Unset: the search above.
for _key, _var, _type in (("policy_temperature", "CONDUCTOR_ARENA_TEMPERATURE", float),
                          ("pw_c", "CONDUCTOR_ARENA_PW_C", float),
                          ("c_puct", "CONDUCTOR_ARENA_C_PUCT", float),
                          ("max_depth", "CONDUCTOR_ARENA_MAX_DEPTH", int)):
    if os.environ.get(_var):
        EVAL_CFG[_key] = _type(os.environ[_var])


@dataclass
class Anchor:
    """An opponent of FIXED strength to measure the candidate against."""
    name: str
    backend: str                     # "heuristic" | "material" | "libtorch"
    elo: float = 0.0                 # known/assigned rating of the anchor
    weights: Optional[str] = None    # frozen jit .pt (libtorch backend only)
    cycle: int = 1                   # heuristic only: FIXED cycle (freezes the strength)
    sims: int = 400                  # anchor's thinking time (FIXED)


def default_anchors() -> List[Anchor]:
    """Minimal always-available anchor: cycle 1's heuristic, ELO 0 by
    convention. It's the stable origin of the strength scale."""
    return [Anchor(name="heuristic_c1", backend="heuristic", elo=0.0, cycle=1, sims=EVAL_CFG["n_simulations"])]


def load_anchors(path: str) -> List[Anchor]:
    """Loads a set of anchors from JSON (a list of objects with Anchor's
    keys). Checkpoints are listed with the anchored Elo measured for them."""
    with open(path) as f:
        raw = json.load(f)
    anchors = []
    for o in raw:
        anchors.append(Anchor(
            name=o["name"], backend=o["backend"], elo=float(o.get("elo", 0.0)),
            weights=o.get("weights"), cycle=int(o.get("cycle", 1)),
            sims=int(o.get("sims", EVAL_CFG["n_simulations"])),
        ))
    return anchors


# ------------------------------------------------------------------
# Anchor-checkpoint registry
# ------------------------------------------------------------------
# Every ANCHOR_ARCHIVE_EVERY cycles the conductor freezes the champion as a
# new anchor, with the anchored Elo measured for it at that cycle, so that
# later cycles are measured against anchors of nearby strength. The anchors
# live with the run's networks (./weights/anchors in the folder the conductor
# runs in); PLAZ_ANCHOR_DIR overrides it.
ANCHOR_DIR = os.path.abspath(os.environ.get("PLAZ_ANCHOR_DIR") or os.path.join("weights", "anchors"))
REGISTRY = os.path.join(ANCHOR_DIR, "registry.json")


def load_registry(path: str = REGISTRY) -> List[Anchor]:
    """Currently registered checkpoint-anchors (empty if it doesn't exist)."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        raw = json.load(f)
    return [Anchor(name=o["name"], backend=o.get("backend", "libtorch"), elo=float(o["elo"]),
                   weights=o.get("weights"), cycle=int(o.get("cycle", 1)),
                   sims=int(o.get("sims", EVAL_CFG["n_simulations"])))
            for o in raw]


def archive_checkpoint(candidate_jit: str, cycle: int, elo: float, sims: Optional[int] = None,
                       keep: int = 3, path: str = REGISTRY) -> List[Anchor]:
    """Freezes candidate_jit as the cycle's checkpoint-anchor with ELO=elo,
    and updates the registry keeping only the last `keep` (orphaned .pt files
    are removed). Returns the updated registry."""
    import shutil
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    if sims is None:
        sims = EVAL_CFG["n_simulations"]
    dst = os.path.join(ANCHOR_DIR, f"net_c{cycle}_jit.pt")
    shutil.copy2(candidate_jit, dst)

    reg = []
    if os.path.exists(path):
        with open(path) as f:
            reg = json.load(f)
    reg.append(dict(name=f"ckpt_c{cycle}", backend="libtorch", elo=round(float(elo), 1),
                    weights=dst, cycle=cycle, sims=sims))
    reg = reg[-keep:]  # keep only the last `keep`

    kept = {os.path.abspath(o["weights"]) for o in reg if o.get("weights")}
    for fn in os.listdir(ANCHOR_DIR):
        if fn.startswith("net_c") and fn.endswith("_jit.pt"):
            full = os.path.abspath(os.path.join(ANCHOR_DIR, fn))
            if full not in kept:
                try:
                    os.remove(full)
                except OSError:
                    pass

    with open(path, "w") as f:
        json.dump(reg, f, indent=2)
    return load_registry(path)


# ------------------------------------------------------------------
# ELO math
# ------------------------------------------------------------------
def _score_to_elo(score: float) -> float:
    """ELO difference (side A - side B) given A's fractional score.
    Standard logistic formula: elo = -400*log10(1/score - 1)."""
    return -400.0 * math.log10(1.0 / score - 1.0)


def elo_from_results(wins_a: int, draws: int, wins_b: int):
    """From (wins A, draws, wins B) computes:
      score      = (wins_a + 0.5*draws) / n   (from A's = the candidate's point of view)
      elo_diff   = ELO(A) - ELO(B)
      (elo_lo, elo_hi) = 95% CI on elo_diff, propagated from the score.

    The standard error on the score uses the PER-GAME variance of scores in
    {1, 0.5, 0} (correctly handles draws, which reduce variance), not the
    Bernoulli wins/losses. The score is then "clamped" away from 0 and 1 (by
    half a half-point = 1/(2n)) to avoid infinite ELO when one side crushes
    the other — the CI still reflects the real uncertainty.
    """
    n = wins_a + draws + wins_b
    if n == 0:
        return dict(n=0, score=float("nan"), elo=float("nan"), elo_lo=float("nan"), elo_hi=float("nan"))

    score = (wins_a + 0.5 * draws) / n
    # Per-game variance of the scores (mean = score).
    var_game = (wins_a * (1.0 - score) ** 2 + draws * (0.5 - score) ** 2 + wins_b * (0.0 - score) ** 2) / n
    se = math.sqrt(var_game / n) if n > 0 else 0.0

    eps = 1.0 / (2.0 * n)  # continuity clamp (half a half-point)

    def clamp(s: float) -> float:
        return min(1.0 - eps, max(eps, s))

    elo = _score_to_elo(clamp(score))
    elo_lo = _score_to_elo(clamp(score - 1.96 * se))
    elo_hi = _score_to_elo(clamp(score + 1.96 * se))
    return dict(n=n, score=score, se=se, elo=elo, elo_lo=elo_lo, elo_hi=elo_hi)


def combine_anchored(rows: List[dict]) -> Optional[dict]:
    """Combines the anchored-ELO estimates from multiple anchors into a
    single estimate, weighting each by the inverse variance (anchors close in
    strength to the candidate — score ~0.5 — have a tighter CI and weigh
    more)."""
    usable = [r for r in rows if math.isfinite(r["anchored_elo"]) and math.isfinite(r["anchored_elo_hi"])
              and r["anchored_elo_hi"] > r["anchored_elo_lo"]]
    if not usable:
        return None
    num = den = 0.0
    for r in usable:
        sigma = (r["anchored_elo_hi"] - r["anchored_elo_lo"]) / (2.0 * 1.96)
        if sigma <= 0:
            continue
        w = 1.0 / (sigma * sigma)
        num += w * r["anchored_elo"]
        den += w
    if den <= 0:
        return None
    elo = num / den
    sigma_comb = math.sqrt(1.0 / den)
    return dict(anchored_elo=elo, anchored_elo_lo=elo - 1.96 * sigma_comb,
                anchored_elo_hi=elo + 1.96 * sigma_comb)


# ------------------------------------------------------------------
# Running a match against an anchor
# ------------------------------------------------------------------
def _search_flags(cfg: dict, prefix: str = "") -> list:
    flags = []
    for key, val in cfg.items():
        flags += ["--" + prefix + key.replace("_", "-"), str(val)]
    return flags


def run_anchor_match(candidate_jit: str, anchor: Anchor, cycle: int, n_games: int,
                     n_threads: int, device: str, fp16: bool, seed: int,
                     candidate_backend: str = "libtorch") -> dict:
    """Plays n_games games of candidate (side A) vs anchor (side B) by
    invoking the C++ binary (--mode arena, per-side backend). Returns the
    parsed JSON.

    candidate_backend is "libtorch" in production (the candidate is the
    network); "heuristic"/"material" can be passed to measure a non-neural
    candidate (e.g. cycle 1's own heuristic, or to validate the chain without
    a GPU)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    sprt_out = os.path.join(OUT_DIR, f"anchor_c{cycle}_{anchor.name}.json")

    # Candidate = side A. Eval config without a prefix. Anchor = side B,
    # config with the "opp-" prefix, n_simulations overridden by the anchor's
    # fixed "thinking time". cycle (= cycle_a) fixes the strength if the
    # candidate is heuristic; for libtorch it's just a label/seed.
    cand_cfg = dict(EVAL_CFG)
    anch_cfg = dict(EVAL_CFG)
    anch_cfg["n_simulations"] = anchor.sims

    args = [
        ENGINE_EXE, "--mode", "arena", "--cycle", str(cycle),
        "--n-games", str(n_games), "--n-threads", str(n_threads),
        "--backend-a", candidate_backend, "--backend-b", anchor.backend,
        "--cycle-b", str(anchor.cycle),
        "--sprt-out", sprt_out, "--base-seed", str(seed),
        "--device", device, "--fp16", "true" if fp16 else "false",
        "--max-plies", str(ARENA_MAX_PLIES), "--open-policy-plies", str(OPEN_POLICY_PLIES_ARENA),
        "--quickdraw-halfmoves", str(ARENA_QUICKDRAW_HALFMOVES),
        "--resign-enable", "true",
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(RESIGN_VALUE),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY),
    ] + _search_flags(cand_cfg) + _search_flags(anch_cfg, prefix="opp-")

    if candidate_backend == "libtorch":
        args += ["--weights-jit", candidate_jit]
    if anchor.backend == "libtorch":
        if not anchor.weights:
            raise ValueError(f"anchor '{anchor.name}' is libtorch but has no 'weights'")
        args += ["--weights-jit-opponent", anchor.weights]

    # Tablebase adjudication also in evaluation games (consistent with
    # explore/arena). Path from env SYZYGY_PATH; empty = disabled.
    syzygy_path = os.environ.get("SYZYGY_PATH", "")
    if syzygy_path:
        args += ["--syzygy-path", syzygy_path]
    # Underpromotions, as in the run's own games (the conductor sets it from
    # CONDUCTOR_UNDERPROMOTION); anchors without the promotion head promote
    # to a queen.
    if os.environ.get("PLAZ_UNDERPROMOTION") == "1":
        args += ["--underpromotion", "true"]

    # Retried once if the engine dies of a signal (see conductor.run_engine).
    r = subprocess.run(args)
    if r.returncode < 0:
        print(f"[anchor-eval] the engine died with signal {-r.returncode}; retrying once", flush=True)
        r = subprocess.run(args)
    if r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, args)
    with open(sprt_out) as f:
        return json.load(f)


def _append_csv(row: dict):
    header = ["timestamp", "cycle", "candidate", "anchor", "anchor_backend", "anchor_elo",
              "n_games", "wins", "draws", "losses", "score", "elo_diff", "elo_diff_lo",
              "elo_diff_hi", "anchored_elo", "anchored_elo_lo", "anchored_elo_hi"]
    os.makedirs(os.path.dirname(ELO_CSV), exist_ok=True)
    new = not os.path.exists(ELO_CSV)
    with open(ELO_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})


# ------------------------------------------------------------------
# Main API
# ------------------------------------------------------------------
def evaluate(candidate_jit: str, cycle: int, anchors: Optional[List[Anchor]] = None,
             n_games: int = 100, n_threads: Optional[int] = None, device: str = "cuda",
             fp16: bool = True, log_csv: bool = True, candidate_backend: str = "libtorch") -> dict:
    """Measures the candidate's anchored ELO against all anchors, logs to
    CSV, and returns a summary dict (per-anchor + combined estimate)."""
    if anchors is None:
        anchors = default_anchors()
    if n_threads is None:
        n_threads = os.cpu_count() or 4

    rows = []
    label = os.path.basename(candidate_jit) if candidate_backend == "libtorch" else candidate_backend
    print(f"[anchor-eval] cycle={cycle} candidate={label} "
          f"anchors={[a.name for a in anchors]} games/anchor={n_games}")
    for i, anchor in enumerate(anchors):
        seed = BASE_SEED + cycle * 999983 + i * 31337
        res = run_anchor_match(candidate_jit, anchor, cycle, n_games, n_threads, device, fp16, seed,
                               candidate_backend=candidate_backend)
        wa, wb, d = res["wins_a"], res["wins_b"], res["draws"]
        e = elo_from_results(wa, d, wb)
        row = dict(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), cycle=cycle,
            candidate=label, anchor=anchor.name,
            anchor_backend=anchor.backend, anchor_elo=anchor.elo,
            n_games=e["n"], wins=wa, draws=d, losses=wb,
            score=round(e["score"], 4), elo_diff=round(e["elo"], 1),
            elo_diff_lo=round(e["elo_lo"], 1), elo_diff_hi=round(e["elo_hi"], 1),
            anchored_elo=round(anchor.elo + e["elo"], 1),
            anchored_elo_lo=round(anchor.elo + e["elo_lo"], 1),
            anchored_elo_hi=round(anchor.elo + e["elo_hi"], 1),
        )
        rows.append(row)
        if log_csv:
            _append_csv(row)
        print(f"  vs {anchor.name:16s} [{anchor.backend}] "
              f"W-D-L={wa}-{d}-{wb} score={e['score']:.3f} "
              f"elo_diff={e['elo']:+.0f} ({e['elo_lo']:+.0f}..{e['elo_hi']:+.0f})  "
              f"=> anchored ELO ~ {anchor.elo + e['elo']:.0f} "
              f"[{anchor.elo + e['elo_lo']:.0f}..{anchor.elo + e['elo_hi']:.0f}]")

    combined = combine_anchored(rows)
    if combined:
        print(f"[anchor-eval] COMBINED anchored ELO ~ {combined['anchored_elo']:.0f} "
              f"[{combined['anchored_elo_lo']:.0f}..{combined['anchored_elo_hi']:.0f}]")
    return dict(cycle=cycle, rows=rows, combined=combined)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Anchored evaluation (absolute ELO) of the candidate model.")
    p.add_argument("--candidate", required=True, help="path to the candidate TorchScript model (*_jit.pt)")
    p.add_argument("--cycle", type=int, required=True, help="cycle number (for logging/seed)")
    p.add_argument("--anchors", default=None, help="JSON with the anchor set (default: cycle-1 heuristic)")
    p.add_argument("--n-games", type=int, default=100)
    p.add_argument("--n-threads", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fp16", default="true")
    p.add_argument("--sims", type=int, default=None,
                   help="override the thinking time (n_simulations) of the candidate and heuristic "
                        "anchors; useful for a quick smoke test (default: EVAL_CFG=400)")
    p.add_argument("--candidate-backend", default="libtorch", choices=["libtorch", "heuristic", "material"],
                   help="candidate backend (default libtorch; heuristic/material to test without a network/GPU)")
    p.add_argument("--no-csv", action="store_true", help="don't append to the log CSV")
    args = p.parse_args()

    # --sims lowers the thinking time BEFORE building the default anchors
    # (which read EVAL_CFG["n_simulations"]).
    if args.sims is not None:
        EVAL_CFG["n_simulations"] = args.sims

    anchors = load_anchors(args.anchors) if args.anchors else default_anchors()
    fp16 = str(args.fp16).lower() in ("1", "true", "yes")
    evaluate(args.candidate, args.cycle, anchors, n_games=args.n_games,
             n_threads=args.n_threads, device=args.device, fp16=fp16, log_csv=not args.no_csv,
             candidate_backend=args.candidate_backend)


if __name__ == "__main__":
    main()
