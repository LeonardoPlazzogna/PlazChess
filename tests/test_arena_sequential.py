"""Behavior test of the post-warmup sequential arena in conductor.py.

  1. A clearly weaker candidate stops after one block, a clearly stronger one
     too; a candidate as strong as the champion plays up to ARENA_MAX_GAMES.
  2. Every block has its own seed and result file, and asks the engine for
     tree reuse.
  3. arena_promotes: the SPRT's accept promotes, its reject does not even
     above PROMOTE_MIN_SCORE, and when it is undecided PROMOTE_MIN_SCORE
     decides; in warmup the floor decides.

The engine is replaced by a stub; runs in a temporary folder. Needs PyTorch
(conductor.py imports train.py). Exit code 0 = all passed.
usage: python tests/test_arena_sequential.py
"""
import importlib.util
import json
import os
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="arena_seq_test_"))
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


calls = []
per_block = (0, 0, 0)


def stub(args, timeout_s=0.0):
    args = [str(a) for a in args]
    calls.append(args)
    n = int(args[args.index("--n-games") + 1])
    w, d, l = per_block
    scale = n / float(w + d + l)
    with open(args[args.index("--sprt-out") + 1], "w") as f:
        json.dump(dict(wins_a=round(w * scale), draws=round(d * scale), wins_b=round(l * scale)), f)
    return []


c.run_logged = stub
B, M = c.ARENA_BLOCK_GAMES, c.ARENA_MAX_GAMES


def play(wdl):
    global per_block
    per_block = wdl
    calls.clear()
    return c.run_arena_sequential(20, 8, "libtorch", "a.pt", "b.pt")


r = play((30, 10, 56))
check("weaker candidate: stops after one block", r["blocks"] == 1 and r["sprt"] == "reject",
      f"{r['blocks']} blocks, sprt {r['sprt']}")
r = play((70, 10, 16))
check("stronger candidate: stops after one block", r["blocks"] == 1 and r["sprt"] == "accept",
      f"{r['blocks']} blocks, sprt {r['sprt']}")
r = play((44, 8, 44))
check("equal candidate: plays up to the maximum", r["blocks"] == M // B and r["sprt"] == "continue"
      and r["wins_a"] + r["draws"] + r["wins_b"] == M, f"{r['blocks']} blocks, {r['wins_a'] + r['draws'] + r['wins_b']} games")
seeds = [a[a.index("--base-seed") + 1] for a in calls]
files = [a[a.index("--sprt-out") + 1] for a in calls]
reuse = {a[a.index("--arena-reuse-tree") + 1] for a in calls}
check("blocks: own seed and result file, tree reuse asked",
      len(set(seeds)) == len(calls) and len(set(files)) == len(calls) and reuse == {"true"},
      f"seeds {seeds}, reuse {reuse}")


def res(w, d, l):
    return dict(wins_a=w, draws=d, wins_b=l)


p_acc = c.arena_promotes(30, res(250, 30, 104))
p_rej = c.arena_promotes(30, res(30, 10, 56))
p_mid = c.arena_promotes(30, res(200, 20, 164))
p_low = c.arena_promotes(30, res(180, 20, 184))
p_warm = c.arena_promotes(5, res(37, 6, 53))
check("promotion: accept yes, reject no", p_acc[0] and p_acc[2] == "accept" and not p_rej[0] and p_rej[2] == "reject",
      f"accept {p_acc}, reject {p_rej}")
check("promotion: undecided -> PROMOTE_MIN_SCORE", p_mid[0] and p_mid[2] == "continue" and not p_low[0],
      f"{p_mid} / {p_low}")
check("promotion: warmup floor", p_warm[0] == (p_warm[1] >= c.WARMUP_MIN_SCORE), f"{p_warm}")

print("\nAll sequential arena checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
