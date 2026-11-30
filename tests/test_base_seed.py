"""Behavior test of CONDUCTOR_BASE_SEED (conductor.BASE_SEED).

  1. Default 42; the variable sets it.
  2. The explore and arena games of a cycle take their seeds from it: two
     seeds give different engine seeds, and the default gives 42 + 2 * 100000
     to the first explore run.

Exit code 0 = all passed. usage: python tests/test_base_seed.py
"""
import importlib.util
import os
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="base_seed_test_"))
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load(seed):
    if seed is None:
        os.environ.pop("CONDUCTOR_BASE_SEED", None)
    else:
        os.environ["CONDUCTOR_BASE_SEED"] = str(seed)
    spec = importlib.util.spec_from_file_location(f"conductor_{seed}", os.path.join(repo, "conductor.py"))
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    return c


def engine_seeds(c):
    """--base-seed of the explore of cycle 3 and of the arena block 1 of cycle 3."""
    seen = []

    def fake_run_engine(args, phase):
        seen.append(int(args[args.index("--base-seed") + 1]))
        return []

    c.run_engine = fake_run_engine
    c.run_explore(3, 4, 1, "heuristic", "")
    try:
        c.run_arena(3, 4, 1, "heuristic", "", "", block=1)
    except Exception:
        pass  # no engine ran, so there is no result file: only the seed it was given matters
    return seen


default, other = load(None), load(4242)
check("default 42, the variable sets it", default.BASE_SEED == 42 and other.BASE_SEED == 4242,
      f"{default.BASE_SEED}, {other.BASE_SEED}")
s0, s1 = engine_seeds(default), engine_seeds(other)
check("explore seed by default", s0[:1] == [42 + 2 * 100000], f"{s0}")
check("another seed, other engine seeds", len(s1) == len(s0) == 2 and all(a != b for a, b in zip(s0, s1)),
      f"{s0} vs {s1}")

print("\nAll base seed checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
