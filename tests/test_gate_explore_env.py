"""Behavior test of the conductor options for the explore search and the
promotion test.

  1. Defaults: SPRT 0.50 vs 0.55, score floor 0.53, explore search
     pw_c 3 and c_puct 1.5.
  2. CONDUCTOR_EXPLORE_PW_C / _C_PUCT reach the explore engine's command line
     and leave the arena's search alone.
  3. SPRT 0.45 vs 0.50 with floor 0.475 promotes a candidate
     about as strong as the champion that the default keeps out, and still
     rejects one clearly worse.

Exit code 0 = all passed. usage: python tests/test_gate_explore_env.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="gate_explore_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_EXPLORE_PW_C", "CONDUCTOR_EXPLORE_C_PUCT", "CONDUCTOR_EXPLORE_PW_ALPHA",
        "CONDUCTOR_SPRT_P0", "CONDUCTOR_SPRT_P1", "CONDUCTOR_PROMOTE_MIN_SCORE")
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load(**env):
    for v in VARS:
        os.environ.pop(v, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    spec = importlib.util.spec_from_file_location(f"conductor_{len(env)}", os.path.join(repo, "conductor.py"))
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    return c


def flag(args, name):
    return args[args.index(name) + 1]


def engine_args(c):
    seen = {}

    def fake_run_engine(args, phase):
        seen[phase.split()[0]] = args
        return []

    c.run_engine = fake_run_engine
    c.run_explore(20, 4, 1, "heuristic", "")
    try:
        c.run_arena(20, 4, 1, "heuristic", "", "", block=1)
    except Exception:
        pass  # no engine ran, so there is no result file: only its command line matters
    return seen


d = load()
check("defaults: SPRT 0.50/0.55, floor 0.53, explore pw_c 3 c_puct 1.5",
      (d.SPRT_P0, d.SPRT_P1, d.PROMOTE_MIN_SCORE, d.CFG_EXPLORE["pw_c"], d.CFG_EXPLORE["c_puct"])
      == (0.50, 0.55, 0.53, 3.0, 1.5))
a = engine_args(d)
check("default command lines", flag(a["EXPLORE"], "--pw-c") == "3.0" and flag(a["EXPLORE"], "--c-puct") == "1.5"
      and flag(a["ARENA"], "--pw-c") == "3.0" and flag(a["ARENA"], "--c-puct") == "1.1")

ex = load(CONDUCTOR_EXPLORE_PW_C=1.0, CONDUCTOR_EXPLORE_C_PUCT=1.0)
a = engine_args(ex)
check("explore options: the explore search changes", flag(a["EXPLORE"], "--pw-c") == "1.0" and flag(a["EXPLORE"], "--c-puct") == "1.0",
      " ".join(a["EXPLORE"][a["EXPLORE"].index("--pw-c") - 2:a["EXPLORE"].index("--pw-c") + 2]))
check("explore options: the arena search does not", flag(a["ARENA"], "--pw-c") == "3.0" and flag(a["ARENA"], "--c-puct") == "1.1")

low = load(CONDUCTOR_SPRT_P0=0.45, CONDUCTOR_SPRT_P1=0.50, CONDUCTOR_PROMOTE_MIN_SCORE=0.475)
cases = {  # W-D-L after warmup (cycle 20)
    "0.52 over 384": dict(wins_a=195, draws=9, wins_b=180),
    "0.49 over 384": dict(wins_a=180, draws=16, wins_b=188),
    "0.35 over 192": dict(wins_a=60, draws=14, wins_b=118),
}
res = {name: (d.arena_promotes(20, r)[0], low.arena_promotes(20, r)[0]) for name, r in cases.items()}
check("0.52 over 384: kept out by default, promoted by 0.45 vs 0.50", res["0.52 over 384"] == (False, True), str(res))
check("0.49 over 384: kept out by default, promoted by 0.45 vs 0.50", res["0.49 over 384"] == (False, True))
check("0.35 over 192: rejected by both", res["0.35 over 192"] == (False, False))
check("0.45 vs 0.50 rejects a clearly worse candidate with the SPRT", low.arena_promotes(20, cases["0.35 over 192"])[2] == "reject")

os.chdir(repo)
for v in VARS:
    os.environ.pop(v, None)
shutil.rmtree(tmp, ignore_errors=True)
print("\nAll explore and gate option checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
