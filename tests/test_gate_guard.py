"""Behavior test of the guard gate (CONDUCTOR_GATE=guard), the long run's
promotion rule.

  1. Defaults: the SPRT gate; the guard plays 96 games, floor 0.45.
  2. Which arena decides: during warmup a fixed arena of ARENA_GAMES; after
     it the guard plays one arena of GUARD_GAMES (CONDUCTOR_GUARD_GAMES
     changes it), the SPRT gate the sequential arena.
  3. The guard's decision: a candidate about as strong as the champion passes
     where the SPRT gate keeps it out; the floor is inclusive; a clearly worse
     one is stopped; warmup keeps its own floor.
  4. An unknown CONDUCTOR_GATE stops the conductor at start.

Exit code 0 = all passed. usage: python tests/test_gate_guard.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="gate_guard_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_GATE", "CONDUCTOR_GUARD_GAMES", "CONDUCTOR_GUARD_MIN_SCORE")
failed = []
loads = 0


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load(**env):
    global loads
    loads += 1
    for v in VARS:
        os.environ.pop(v, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    spec = importlib.util.spec_from_file_location(f"conductor_{loads}", os.path.join(repo, "conductor.py"))
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    return c


def arenas(c, cycle):
    """The arenas the promotion of `cycle` plays, with the engine runs stubbed."""
    calls = []

    def fake_run_arena(cycle, n_games, n_threads, backend, weights_jit_a, weights_jit_b, block=0):
        calls.append(("fixed", n_games))
        return dict(wins_a=1, wins_b=1, draws=0)

    def fake_sequential(cycle, n_threads, backend, weights_jit_a, weights_jit_b):
        calls.append(("sequential", None))
        return dict(wins_a=1, wins_b=1, draws=0)

    c.run_arena = fake_run_arena
    c.run_arena_sequential = fake_sequential
    c.play_gate_arena(cycle, 1, "libtorch", "candidate.pt", "champion.pt")
    return calls


def wdl(w, d, l):
    return dict(wins_a=w, draws=d, wins_b=l)


try:
    d = load()
    check("defaults: SPRT gate; guard 96 games, floor 0.45",
          (d.GATE, d.GUARD_GAMES, d.GUARD_MIN_SCORE, d.PROMOTE_WARMUP_CYCLES) == ("sprt", 96, 0.45, 15),
          f"{d.GATE} {d.GUARD_GAMES} {d.GUARD_MIN_SCORE}")
    g = load(CONDUCTOR_GATE="guard")

    check("warmup: a fixed arena of ARENA_GAMES, either gate",
          arenas(d, 10) == [("fixed", 96)] and arenas(g, 10) == [("fixed", 96)])
    check("after warmup, SPRT gate: the sequential arena", arenas(d, 20) == [("sequential", None)])
    check("after warmup, guard: one arena of 96 games", arenas(g, 20) == [("fixed", 96)])
    g2 = load(CONDUCTOR_GATE="guard", CONDUCTOR_GUARD_GAMES=192, CONDUCTOR_GUARD_MIN_SCORE=0.47)
    check("CONDUCTOR_GUARD_GAMES / _MIN_SCORE", arenas(g2, 20) == [("fixed", 192)] and g2.GUARD_MIN_SCORE == 0.47)

    cases = [  # (name, W-D-L, cycle, guard promotes, SPRT gate promotes)
        ("0.521 over 96, about even", wdl(49, 2, 45), 20, True, False),
        ("0.458 over 96, a little worse", wdl(42, 4, 50), 20, True, False),
        ("0.450 exactly (over 40): the floor is inclusive", wdl(17, 2, 21), 20, True, False),
        ("0.448 over 96, under the floor", wdl(41, 4, 51), 20, False, False),
        ("0.208 over 96, a collapsed candidate", wdl(20, 0, 76), 20, False, False),
        ("0.417 during warmup: the warmup floor 0.40", wdl(40, 0, 56), 10, True, True),
        ("0.417 after warmup", wdl(40, 0, 56), 20, False, False),
    ]
    for name, r, cycle, want_guard, want_sprt in cases:
        got_g = g.arena_promotes(cycle, r)
        got_d = d.arena_promotes(cycle, r)
        check(f"{name}: guard {want_guard}, SPRT gate {want_sprt}",
              got_g[0] == want_guard and got_d[0] == want_sprt,
              f"guard {got_g[0]} (score {got_g[1]:.3f}), SPRT gate {got_d[0]} ({got_d[2]})")

    try:
        load(CONDUCTOR_GATE="always")
        check("an unknown gate stops the conductor", False, "it loaded")
    except SystemExit as e:
        check("an unknown gate stops the conductor", "sprt or guard" in str(e), str(e))
finally:
    for v in VARS:
        os.environ.pop(v, None)
    os.chdir(repo)
    shutil.rmtree(tmp, ignore_errors=True)

print("gate guard: all passed" if not failed else f"gate guard: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
