"""Behavior test of the rating estimate of stockfish_ladder.py (no engine run).

  1. Half the points against one level: the rating is that level.
  2. Two levels with mirror scores: the rating is halfway, and the interval
     contains it and narrows with more games.
  3. A level beaten 76% of the time: about +200 over it.
  4. All games won: the upper end is not bounded (it reaches the search range).

Exit code 0 = all passed. usage: python tests/test_stockfish_ladder.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stockfish_ladder as sl  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


r, lo, hi = sl.rating_estimate([(1700, 40, 20, 40)])
check("half the points: the level", abs(r - 1700) < 1 and lo < 1700 < hi, f"{r:.0f} [{lo:.0f}..{hi:.0f}]")

r, lo, hi = sl.rating_estimate([(1400, 64, 0, 36), (1700, 36, 0, 64)])
r4, lo4, hi4 = sl.rating_estimate([(1400, 256, 0, 144), (1700, 144, 0, 256)])
check("mirror scores: halfway, narrower with more games",
      abs(r - 1550) < 1 and abs(r4 - 1550) < 1 and (hi4 - lo4) < (hi - lo) / 1.8,
      f"{r:.0f} [{lo:.0f}..{hi:.0f}] -> [{lo4:.0f}..{hi4:.0f}]")

r, lo, hi = sl.rating_estimate([(2000, 76, 0, 24)])
check("76% against a level: about +200", abs(r - (2000 + 400 * __import__('math').log10(76 / 24))) < 1, f"{r:.0f}")

r, lo, hi = sl.rating_estimate([(2000, 50, 0, 0)])
check("all won: no upper bound", hi >= 4999 and lo > 2000, f"{r:.0f} [{lo:.0f}..{hi:.0f}]")

print("\nAll ladder estimate checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
