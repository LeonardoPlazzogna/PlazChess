"""Behavior test of the per-game sample cap (conductor.MAX_SAMPLES_PER_GAME).

  1. The cap covers every position a game can record: MAX_PLIES plies plus
     the SYZYGY_RESCORE_PLIES + 1 endgame samples of the DTZ line.
  2. With the cap computed the same way, the engine's data equal the data
     with no cap at all (cap 0: no game is cut), while a cap under the ply limit
     cuts games: heuristic games with a 60-ply limit, many of which reach it.

Needs the engine (conductor.ENGINE_EXE). Exit code 0 = all passed.
usage: python tests/test_sample_cap.py
"""
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


check("cap covers every position a game can record",
      c.MAX_SAMPLES_PER_GAME >= c.MAX_PLIES + c.SYZYGY_RESCORE_PLIES + 1,
      f"cap {c.MAX_SAMPLES_PER_GAME}, {c.MAX_PLIES} plies + {c.SYZYGY_RESCORE_PLIES + 1} endgame samples")

plies = 60
with tempfile.TemporaryDirectory() as tmp:
    def play(cap):
        out = os.path.join(tmp, f"cap{cap}")
        os.makedirs(out)
        subprocess.run([c.ENGINE_EXE, "--mode", "explore", "--n-games", "30", "--n-threads", "1",
                        "--base-seed", "11", "--max-plies", str(plies), "--max-samples-per-game", str(cap),
                        "--out-dir", out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with np.load(os.path.join(out, "dataset_explore_thread0_c1.npz")) as d:
            return {k: d[k] for k in d.files}

    free = play(0)  # 0 = no cap
    capped = play(plies + c.SYZYGY_RESCORE_PLIES + 1)
    short = play(plies - 20)
    same = free.keys() == capped.keys() and all(np.array_equal(free[k], capped[k]) for k in free)
    check("cap = plies + endgame samples: no game cut", same, f"{len(free['Z'])} samples either way")
    check("cap under the ply limit: games cut", len(short["Z"]) < len(free["Z"]),
          f"{len(short['Z'])} samples instead of {len(free['Z'])}")

print("\nAll sample cap checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
