# calibrate_search.py
# ============================================================
# Calibration of SEARCH hyperparameters (at FIXED weights): c_puct,
# n_simulations, policy_temperature. These affect the network's playing
# strength WITHOUT retraining, so they're measured with a static benchmark.
#
# METHOD: COORDINATE sweep. For each parameter, its value is varied while
# keeping the others at the REFERENCE, and the model with the config under
# test (side A) plays AGAINST ITSELF with the reference config (side B), same
# weights. The win rate -> differential ELO tells whether that setting is
# better for THIS network. Reuses the C++ arena (--backend-a/-b libtorch, same
# weights, per-side config) and the ELO math from evaluate_anchors.
#
# WHAT IT'S FOR:
#   - calibrating the EVAL/arena config (c_puct, low temperature) -> reliable
#     ELO measurements and promotion decisions;
#   - finding the KNEE of n_simulations (ELO gained per doubling of sims vs.
#     time cost) -> compute allocation on a single 4090.
#
# WARNING: do NOT use this tool for the SELF-PLAY (exploration) temperature.
# That one shouldn't be calibrated on immediate strength: low temperature
# plays stronger right now but kills exploration and learning. Here only the
# fixed-weights search is calibrated (the "strength with a frozen network"
# category).
#
# USAGE:
#   # full sweep (c_puct, sims, temperature) on the checkpoint:
#   python calibrate_search.py --candidate weights/best_net_jit.pt --device cuda
#   # only the sims knee, with more games:
#   python calibrate_search.py --candidate <jit> --sims 200,400,800,1600 --n-games 100
#   # test without a GPU (search sweep on the heuristic backend):
#   python calibrate_search.py --backend heuristic --sims 40,80,160 --device cpu
# ============================================================

import argparse
import csv
import json
import os
import subprocess
import time

# Reuse the evaluation infrastructure (stdlib only, no torch).
from evaluate_anchors import (
    ENGINE_EXE, OUT_DIR, BASE_SEED, EVAL_CFG, _search_flags, elo_from_results,
    ARENA_MAX_PLIES, OPEN_POLICY_PLIES_ARENA, ARENA_QUICKDRAW_HALFMOVES,
    RESIGN_AFTER_PLIES, RESIGN_VALUE, RESIGN_CONSEC_PLY,
)

CALIB_CSV = os.path.join(OUT_DIR, "calibrate_search.csv")


def run_match(candidate: str, backend: str, cfg_a: dict, cfg_b: dict, n_games: int,
              n_threads: int, device: str, fp16: bool, seed: int) -> dict:
    """Arena: side A (config under test) vs side B (reference config), SAME
    weights/backend. Returns the JSON with wins_a/wins_b/draws (A = config
    under test)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    sprt_out = os.path.join(OUT_DIR, "calib_match.json")
    args = [
        ENGINE_EXE, "--mode", "arena", "--cycle", "1",
        "--n-games", str(n_games), "--n-threads", str(n_threads),
        "--backend-a", backend, "--backend-b", backend, "--cycle-b", "1",
        "--sprt-out", sprt_out, "--base-seed", str(seed),
        "--device", device, "--fp16", "true" if fp16 else "false",
        "--max-plies", str(ARENA_MAX_PLIES), "--open-policy-plies", str(OPEN_POLICY_PLIES_ARENA),
        "--quickdraw-halfmoves", str(ARENA_QUICKDRAW_HALFMOVES),
        "--resign-enable", "true",
        "--resign-after-plies", str(RESIGN_AFTER_PLIES), "--resign-value", str(RESIGN_VALUE),
        "--resign-consec-ply", str(RESIGN_CONSEC_PLY),
    ] + _search_flags(cfg_a) + _search_flags(cfg_b, prefix="opp-")

    if backend == "libtorch":
        # Same weights on both sides: ONLY the search config varies.
        args += ["--weights-jit", candidate, "--weights-jit-opponent", candidate]
    # Tablebase adjudication if configured (consistent with eval/arena).
    sz = os.environ.get("SYZYGY_PATH", "")
    if sz:
        args += ["--syzygy-path", sz]

    subprocess.run(args, check=True)
    with open(sprt_out) as f:
        return json.load(f)


def _with_ref(values, ref_v):
    """Always include the REFERENCE value in the sweep (control point:
    config==reference -> self-play, expected ~50% / ELO ~0)."""
    out = sorted(set(values) | {ref_v})
    return out


def sweep(candidate, backend, ref_cfg, key, values, n_games, n_threads, device, fp16, sweep_idx):
    ref_v = ref_cfg[key]
    values = _with_ref(values, ref_v)
    print(f"\n=== sweep {key}  (reference={ref_v}) ===")
    print(f"  {'value':>10} {'W-D-L':>12} {'score':>7} {'elo_diff (95% CI)':>22} {'s/game':>10}")
    rows = []
    for i, v in enumerate(values):
        cfg_a = dict(ref_cfg); cfg_a[key] = v   # config UNDER TEST (side A)
        cfg_b = dict(ref_cfg)                    # REFERENCE config (side B)
        seed = BASE_SEED + sweep_idx * 100003 + i * 31337
        t0 = time.time()
        res = run_match(candidate, backend, cfg_a, cfg_b, n_games, n_threads, device, fp16, seed)
        dt = time.time() - t0
        wa, wb, d = res["wins_a"], res["wins_b"], res["draws"]
        e = elo_from_results(wa, d, wb)
        spg = dt / max(1, wa + wb + d)
        mark = "  <-- reference" if v == ref_v else ""
        print(f"  {str(v):>10} {f'{wa}-{d}-{wb}':>12} {e['score']:>7.3f} "
              f"{e['elo']:>+6.0f} [{e['elo_lo']:>+5.0f}..{e['elo_hi']:>+5.0f}] {spg:>9.2f}{mark}")
        rows.append(dict(dim=key, value=v, wins=wa, draws=d, losses=wb,
                         score=round(e["score"], 4), elo_diff=round(e["elo"], 1),
                         elo_lo=round(e["elo_lo"], 1), elo_hi=round(e["elo_hi"], 1),
                         sec_per_game=round(spg, 3), is_ref=int(v == ref_v)))
    # Best for this dimension (maximum ELO).
    best = max(rows, key=lambda r: r["elo_diff"])
    print(f"  -> best {key} = {best['value']} (elo_diff {best['elo_diff']:+.0f} vs reference)")
    if key == "n_simulations":
        print(f"     (for the KNEE: compare elo_diff vs s/game: more sims = stronger but slower)")
    return rows


def _append_csv(rows):
    header = ["timestamp", "dim", "value", "wins", "draws", "losses", "score",
              "elo_diff", "elo_lo", "elo_hi", "sec_per_game", "is_ref"]
    os.makedirs(OUT_DIR, exist_ok=True)
    new = not os.path.exists(CALIB_CSV)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(CALIB_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        for r in rows:
            row = dict(r); row["timestamp"] = ts
            w.writerow({k: row.get(k, "") for k in header})


def _parse_list(s, typ):
    return [typ(x) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="Calibration of search hyperparameters (at fixed weights).")
    p.add_argument("--candidate", default="", help="TorchScript *_jit.pt model (for the libtorch backend)")
    p.add_argument("--backend", default="libtorch", choices=["libtorch", "heuristic", "material"])
    p.add_argument("--n-games", type=int, default=60, help="games per grid point")
    p.add_argument("--n-threads", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fp16", default="true")
    p.add_argument("--c-puct", default=None, help='c_puct values, e.g. "1.0,1.5,2.0,2.5"')
    p.add_argument("--sims", default=None, help='n_simulations values, e.g. "200,400,800,1600"')
    p.add_argument("--temp", default=None, help='policy_temperature values, e.g. "0.25,0.5,1.0"')
    p.add_argument("--ref-sims", type=int, default=None, help="override the n_simulations reference")
    args = p.parse_args()

    if args.backend == "libtorch" and not args.candidate:
        p.error("--candidate is required with --backend libtorch")

    n_threads = args.n_threads or (os.cpu_count() or 4)
    fp16 = str(args.fp16).lower() in ("1", "true", "yes")

    ref_cfg = dict(EVAL_CFG)
    if args.ref_sims:
        ref_cfg["n_simulations"] = args.ref_sims

    c_vals = _parse_list(args.c_puct, float) if args.c_puct else None
    s_vals = _parse_list(args.sims, int) if args.sims else None
    t_vals = _parse_list(args.temp, float) if args.temp else None
    if not any([c_vals, s_vals, t_vals]):  # no dimension given -> full sweep by default
        c_vals = [1.0, 1.5, 2.0, 2.5]
        s_vals = [200, 400, 800, 1600]
        t_vals = [0.25, 0.5, 1.0]

    label = os.path.basename(args.candidate) if args.backend == "libtorch" else args.backend
    print(f"[calibrate] model={label} backend={args.backend} games/point={args.n_games} "
          f"reference={{c_puct:{ref_cfg['c_puct']}, n_simulations:{ref_cfg['n_simulations']}, "
          f"policy_temperature:{ref_cfg['policy_temperature']}}}")

    all_rows, idx = [], 0
    for key, vals in [("c_puct", c_vals), ("n_simulations", s_vals), ("policy_temperature", t_vals)]:
        if vals:
            all_rows += sweep(args.candidate, args.backend, ref_cfg, key, vals,
                              args.n_games, n_threads, args.device, fp16, idx)
            idx += 1

    _append_csv(all_rows)
    print(f"\n[calibrate] table saved to {CALIB_CSV}")
    print("[calibrate] use the 'best per dimension' to set the eval/arena config;")
    print("[calibrate] for sims, pick the value with the best elo_diff / s-game ratio.")


if __name__ == "__main__":
    main()
