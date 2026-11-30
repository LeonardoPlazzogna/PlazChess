"""Rating of a network on Stockfish's scale.

The network plays Stockfish limited to set Elo levels (UCI_LimitStrength,
UCI_Elo), always in the same conditions so that every checkpoint is measured
the same way:
  - Stockfish: 1 thread, 16 MB hash, a fixed number of nodes per move;
  - the network: pw_c 1, c_puct 1.0, --sims simulations, its best move
    (temperature 0), the repetition rule;
  - the openings: lines of the opening book cut at 8 plies, the same ones at
    every call (fixed seed), each played twice with the colors swapped;
  - standard rules: no resignation, tablebase adjudication, draw at 300 plies.

Stockfish's Elo levels are calibrated at 120 s + 1 s against CCRL 40/4, not at
a fixed node count: the numbers are a fixed scale, not the network's Elo on
CCRL.

The rating is the maximum-likelihood one over all the levels together
(logistic model, draws as half a point), with the interval where the log
likelihood is within 1.92 of its maximum (95%).

usage: python stockfish_ladder.py NET_JIT --levels 1400,1700,2000 [--games 100]
           [--nodes 150000] [--sims 600] [--threads 16] [--out DIR] [--label TEXT]
"""
import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_cpp", "build", "selfplay_engine")
# Stockfish: $PLAZ_STOCKFISH, or "stockfish" found on the PATH
STOCKFISH = os.environ.get("PLAZ_STOCKFISH", "stockfish")
# the opening book (book_from_tsv's output): $PLAZ_LADDER_BOOK, or openings/lichess_book.txt here
BOOK = os.environ.get("PLAZ_LADDER_BOOK", os.path.join(HERE, "openings", "lichess_book.txt"))
SYZYGY = os.environ.get("SYZYGY_PATH", "")
OPENING_SEED = 20261023


def expected(rating: float, level: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((level - rating) / 400.0))


def log_likelihood(rating: float, results) -> float:
    """results: [(level, wins, draws, losses)] of the network."""
    ll = 0.0
    for level, w, d, l in results:
        p = min(max(expected(rating, level), 1e-12), 1 - 1e-12)
        ll += (w + 0.5 * d) * math.log(p) + (l + 0.5 * d) * math.log(1 - p)
    return ll


def rating_estimate(results, lo: float = -1000.0, hi: float = 5000.0):
    """(rating, low, high): maximum likelihood and the 95% likelihood interval.
    A bound of the search range means the data do not bound the rating there
    (all games won, or all lost)."""
    def golden_max(f, a, b):
        g = (math.sqrt(5) - 1) / 2
        c, d = b - g * (b - a), a + g * (b - a)
        for _ in range(200):
            if f(c) > f(d):
                b = d
            else:
                a = c
            c, d = b - g * (b - a), a + g * (b - a)
        return (a + b) / 2

    f = lambda r: log_likelihood(r, results)
    best = golden_max(f, lo, hi)
    target = f(best) - 1.92

    def crossing(a, b):  # f(a) >= target > f(b), or the bound b
        if f(b) >= target:
            return b
        for _ in range(100):
            m = (a + b) / 2
            if f(m) >= target:
                a = m
            else:
                b = m
        return (a + b) / 2

    return best, crossing(best, lo), crossing(best, hi)


def play_level(net: str, level: int, args) -> dict:
    out = os.path.join(args.out, f"level_{level}.json")
    cmd = [ENGINE, "--mode", "uci-match", "--backend", "libtorch", "--weights-jit", net,
           "--device", "cuda", "--fp16", "true",
           "--uci-engine", STOCKFISH,
           "--uci-options", f"Threads=1;Hash=16;UCI_LimitStrength=true;UCI_Elo={level}",
           "--uci-go", f"nodes {args.nodes}",
           "--n-games", str(args.games), "--n-threads", str(args.threads),
           "--base-seed", str(OPENING_SEED), "--book-file", BOOK, "--book-plies", "8",
           "--max-plies", "300",
           "--n-simulations", str(args.sims), "--c-puct", "1.0", "--pw-c", "1.0", "--pw-alpha", "0.5",
           "--max-depth", "64", "--policy-temperature", "0", "--root-dirichlet-alpha", "0",
           "--root-dirichlet-eps", "0", "--repetition-draw", "true",
           "--label", f"{args.label} vs Stockfish UCI_Elo {level}", "--result-out", out,
           "--save-pgn", "true", "--out-dir", os.path.join(args.out, f"pgn_{level}")]
    if SYZYGY:
        cmd += ["--syzygy-path", SYZYGY]
    # Underpromotions (PLAZ_UNDERPROMOTION=1, set by the conductor): the
    # network may play them, and Stockfish's own are played as they are, not
    # as queen promotions.
    if os.environ.get("PLAZ_UNDERPROMOTION") == "1":
        cmd += ["--underpromotion", "true"]
    with open(os.path.join(args.out, f"level_{level}.log"), "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f"engine exit {rc} at level {level}, see {args.out}/level_{level}.log")
    with open(out) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("net")
    ap.add_argument("--levels", required=True, help="comma-separated UCI_Elo levels, 1320..3190")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=150000)
    ap.add_argument("--sims", type=int, default=600)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="stockfish_ladder")
    ap.add_argument("--label", default="network")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for level in (int(x) for x in args.levels.split(",")):
        r = play_level(os.path.abspath(args.net), level, args)
        n = r["wins"] + r["draws"] + r["losses"]
        score = (r["wins"] + 0.5 * r["draws"]) / n if n else float("nan")
        rows.append(dict(level=level, wins=r["wins"], draws=r["draws"], losses=r["losses"], score=round(score, 3),
                         errors=r["errors"]))
        print(f"UCI_Elo {level}: {r['wins']}-{r['draws']}-{r['losses']} score {score:.3f}"
              f"{'  errors ' + str(r['errors']) if r['errors'] else ''}", flush=True)
    rating, low, high = rating_estimate([(x["level"], x["wins"], x["draws"], x["losses"]) for x in rows])
    summary = dict(net=os.path.abspath(args.net), label=args.label, nodes=args.nodes, sims=args.sims,
                   games_per_level=args.games, levels=rows, rating=round(rating), rating_low=round(low),
                   rating_high=round(high))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"rating on this scale: {rating:.0f} [{low:.0f}..{high:.0f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
