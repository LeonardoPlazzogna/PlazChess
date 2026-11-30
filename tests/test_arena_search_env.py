"""Behavior test of the arena search options:
CONDUCTOR_ARENA_TEMPERATURE / _PW_C / _C_PUCT / _MAX_DEPTH.

  1. Unset: the arena and the anchored evaluation keep the default search
     (temperature 1, pw_c 3, c_puct 1.1, depth 48).
  2. Set: both sides of the arena's command line change, in those four flags
     only, and the explore command line stays the same.
  3. The anchored evaluation's command line changes the same way on both
     sides, keeping its own 400 simulations and no Dirichlet noise.
  4. A mistyped value stops the conductor at start.

Exit code 0 = all passed. usage: python tests/test_arena_search_env.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
tmp = tempfile.mkdtemp(prefix="arena_search_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_ARENA_TEMPERATURE", "CONDUCTOR_ARENA_PW_C", "CONDUCTOR_ARENA_C_PUCT",
        "CONDUCTOR_ARENA_MAX_DEPTH")
# distinct values, so that a variable read into the wrong key shows
SET = dict(CONDUCTOR_ARENA_TEMPERATURE=0, CONDUCTOR_ARENA_PW_C=1.5, CONDUCTOR_ARENA_C_PUCT=1.25,
           CONDUCTOR_ARENA_MAX_DEPTH=64)
SEARCH = ("policy-temperature", "pw-c", "c-puct", "max-depth")
OLD = ("1.0", "3.0", "1.1", "48")
NEW = ("0.0", "1.5", "1.25", "64")
failed = []
n_loads = 0


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load(module, **env):
    global n_loads
    for v in VARS:
        os.environ.pop(v, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    n_loads += 1
    spec = importlib.util.spec_from_file_location(f"{module}_{n_loads}", os.path.join(repo, f"{module}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def flag(args, name):
    return args[args.index(name) + 1]


def search(args):
    """The four search flags of both sides."""
    return tuple(flag(args, f"--{p}{s}") for p in ("", "opp-") for s in SEARCH)


def without_search(args):
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a.lstrip("-").removeprefix("opp-") in SEARCH:
            skip = True
        else:
            out.append(a)
    return out


def conductor_args(c):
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


def anchor_args(ea):
    seen = []

    class Done:
        returncode = 0

    def fake_run(args, *a, **k):
        seen.append(args)
        return Done()

    ea.subprocess.run = fake_run
    try:
        ea.run_anchor_match("cand.pt", ea.default_anchors()[0], 20, 4, 1, "cpu", False, 1)
    except Exception:
        pass  # no result file, as above
    ea.subprocess.run = real_run
    return seen[0]


real_run = __import__("subprocess").run

# 1. unset
d = load("conductor")
check("defaults: CFG_ARENA", d.CFG_ARENA == dict(
    n_simulations=600, c_puct=1.1, max_depth=48, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.08, root_dirichlet_eps=0.0,
    early_stop_enabled=True, early_stop_check_every=12, early_stop_min_visits=48,
    early_stop_best_ratio=0.7, repeat_penalty_at_root=0.10), str(d.CFG_ARENA))
da = conductor_args(d)
check("defaults: arena command line, both sides", search(da["ARENA"]) == OLD * 2, str(search(da["ARENA"])))
ead = load("evaluate_anchors")
check("defaults: EVAL_CFG", ead.EVAL_CFG == dict(
    n_simulations=400, c_puct=1.1, max_depth=48, pw_c=3.0, pw_alpha=0.5,
    policy_temperature=1.0, root_dirichlet_alpha=0.0, root_dirichlet_eps=0.0,
    early_stop_enabled=True, early_stop_check_every=12, early_stop_min_visits=48,
    early_stop_best_ratio=0.7, repeat_penalty_at_root=0.10), str(ead.EVAL_CFG))
dn = anchor_args(ead)
check("defaults: anchor command line, both sides", search(dn) == OLD * 2, str(search(dn)))

# 2. set: the arena
s = load("conductor", **SET)
sa = conductor_args(s)
check("set: arena command line, both sides", search(sa["ARENA"]) == NEW * 2, str(search(sa["ARENA"])))
check("set: the rest of the arena command line unchanged", without_search(sa["ARENA"]) == without_search(da["ARENA"]))
check("set: the explore command line unchanged", sa["EXPLORE"] == da["EXPLORE"])
check("set: 600 simulations, Dirichlet alpha 0.08 eps 0 kept",
      (flag(sa["ARENA"], "--n-simulations"), flag(sa["ARENA"], "--root-dirichlet-alpha"),
       flag(sa["ARENA"], "--root-dirichlet-eps")) == ("600", "0.08", "0.0"))

# 3. set: the anchored evaluation
eas = load("evaluate_anchors", **SET)
sn = anchor_args(eas)
check("set: anchor command line, both sides", search(sn) == NEW * 2, str(search(sn)))
check("set: the rest of the anchor command line unchanged", without_search(sn) == without_search(dn))
check("set: anchors keep 400 simulations and no Dirichlet noise",
      (flag(sn, "--n-simulations"), flag(sn, "--opp-n-simulations"), flag(sn, "--root-dirichlet-alpha"))
      == ("400", "400", "0.0"))

# 4. mistyped values
for var, bad in (("CONDUCTOR_ARENA_MAX_DEPTH", "64.0"), ("CONDUCTOR_ARENA_TEMPERATURE", "zero")):
    try:
        load("conductor", **{var: bad})
        stopped = False
    except ValueError:
        stopped = True
    check(f"{var}={bad} stops the conductor", stopped)

os.chdir(repo)
for v in VARS:
    os.environ.pop(v, None)
shutil.rmtree(tmp, ignore_errors=True)
print("\nAll arena search option checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
