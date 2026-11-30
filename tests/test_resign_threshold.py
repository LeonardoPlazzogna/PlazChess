"""Behavior test of the adaptive resignation threshold in conductor.py.

  1. choose_resign_threshold picks the highest threshold whose false rate in
     the calibration games is within the target (z = 0: the measured
     fraction; default: its upper confidence bound), and -1.0 (nobody
     resigns) without data or when a clean sample is too small to vouch for
     the target.
  2. Wiring: after a cycle whose engine output carries a floors file, the
     next cycle's explore AND arena get the chosen threshold, chosen on the
     floors of the last RESIGN_POOL_CYCLES cycles, and the automatic
     suspension does not override it.

The engine is replaced by a stub; runs in a temporary folder. Needs PyTorch
(conductor.py imports train.py). Exit code 0 = all passed.
usage: python tests/test_resign_threshold.py
"""
import importlib.util
import json
import os
import random
import sys
import tempfile

os.environ["CONDUCTOR_RESIGN_ADAPTIVE"] = "1"
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="resign_test_"))
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


# 1. Synthetic calibration data: sides that went on to lose have floors spread
# over [-1, -0.80]; sides that did not lose over [-0.97, 0.5], so false
# resignations appear only above about -0.97 and grow with the threshold.
# Large enough for the upper bound to vouch for 5% somewhere.
rng = random.Random(1)
samples = [(rng.uniform(-1.0, -0.80), 1) for _ in range(1500)] + \
          [(rng.uniform(-0.97, 0.5), 0) for _ in range(1500)]
def false_rate(s, thr, z):
    w = [lost for f, lost in s if f < thr]
    return c.wilson_upper(len(w) - sum(w), len(w), z), len(w) - sum(w), len(w)


t0 = c.choose_resign_threshold(samples, target=0.05, min_would=20, z=0)
r0, k0, n0 = false_rate(samples, t0, 0)
r0_above = false_rate(samples, t0 + 0.01, 0)[0]
check("threshold, measured fraction: highest within 5%", r0 <= 0.05 and r0_above > 0.05,
      f"t={t0:.2f}: {k0}/{n0} false; at t+0.01 {r0_above:.3f}")
t = c.choose_resign_threshold(samples, target=0.05, min_would=20)
r, k, n = false_rate(samples, t, c.RESIGN_CONFIDENCE_Z)
r_above = false_rate(samples, t + 0.01, c.RESIGN_CONFIDENCE_Z)[0]
check("threshold, upper bound: highest within 5%, never above the measured one",
      r <= 0.05 and r_above > 0.05 and t <= t0,
      f"t={t:.2f}: {k}/{n} false, bound {r:.3f}; at t+0.01 {r_above:.3f}")
check("threshold: -1.0 (no resignation) without enough data", c.choose_resign_threshold(samples[:5]) == -1.0)
clean = [(-0.98, 1)] * 30
check("threshold: 0/30 false is not enough to vouch for 5%",
      c.choose_resign_threshold(clean) == -1.0 and c.choose_resign_threshold(clean, z=0) == -0.50,
      f"bound for 0/30: {c.wilson_upper(0, 30, c.RESIGN_CONFIDENCE_Z):.3f}")

# 2. Wiring through run_explore / run_arena with a stubbed engine. Each
# cycle's calibration sides are different, so the pooling shows.
calls = []
per_cycle = {cyc: [(rng.uniform(-1.0, -0.80), 1) for _ in range(100)] +
                  [(rng.uniform(-0.97 + 0.02 * (cyc - 10), 0.5), 0) for _ in range(100)]
             for cyc in range(10, 14)}


def stub(args, timeout_s=0.0):
    args = [str(a) for a in args]
    calls.append(args)
    if "explore" in args:
        cycle = args[args.index("--cycle") + 1]
        out_dir = args[args.index("--out-dir") + 1]
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"resign_floors_c{cycle}.txt"), "w") as f:
            f.write("# resign_floor lost\n" + "".join(f"{v} {l}\n" for v, l in per_cycle[int(cycle)]))
        return [f"[selfplay_engine] RESIGN-CHECK cycle={cycle} games=1000 would_resign=500 false_resign=60"]
    with open(args[args.index("--sprt-out") + 1], "w") as f:
        json.dump(dict(wins_a=1, wins_b=1, draws=1), f)
    return []


c.run_logged = stub


def arg(flag):
    return calls[-1][calls[-1].index(flag) + 1]


c.run_explore(10, 1000, 8, "libtorch", "w.pt")
first = float(arg("--resign-value"))
stored = c.load_resign_calibration().get("10", {})
t10 = c.choose_resign_threshold(per_cycle[10])
check("cycle without previous data: fixed value", first == c.RESIGN_VALUE, f"resign_value {first}")
check("next threshold stored after the cycle", stored.get("next_threshold") == t10,
      f"stored {stored.get('next_threshold')} (want {t10})")
c.run_explore(11, 1000, 8, "libtorch", "w.pt")
check("next cycle's explore uses it, not suspended",
      float(arg("--resign-value")) == t10 and float(arg("--resign-disable-prob")) == c.RESIGN_DISABLE_PROB,
      f"resign_value {arg('--resign-value')}, disable_prob {arg('--resign-disable-prob')}")
c.run_arena(11, 8, 8, "libtorch", "a.pt", "b.pt")
check("next cycle's arena uses it too", float(arg("--resign-value")) == t10, f"resign_value {arg('--resign-value')}")
check("no qualifying threshold means nobody resigns", t10 == -1.0,
      f"cycle 10 alone gives {t10}")
c.run_explore(12, 1000, 8, "libtorch", "w.pt")
c.run_explore(13, 1000, 8, "libtorch", "w.pt")
stored = c.load_resign_calibration().get("13", {})
want = c.choose_resign_threshold(per_cycle[11] + per_cycle[12] + per_cycle[13])
alone = c.choose_resign_threshold(per_cycle[13])
check("threshold chosen on the last 3 cycles together",
      stored.get("next_threshold") == want and stored.get("pooled_cycles") == [11, 12, 13] and want != alone,
      f"stored {stored.get('next_threshold')} from {stored.get('pooled_cycles')} "
      f"(want {want}; cycle 13 alone {alone})")

print("\nAll resign threshold checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
