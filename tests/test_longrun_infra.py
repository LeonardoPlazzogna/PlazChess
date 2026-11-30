"""Behavior test of the long run's explore and record options.

  1. explore_parts: 2500 in runs of 1250 -> 1250 + 1250; 2500 in 1000 ->
     834 + 833 + 833; 0 = one run.
  2. An explore in two parts, with a stand-in for the engine: two runs of
     1250 games, the second seeded where the first stopped (each game keeps
     its seed of a single run); each run's files kept apart (_p0, _p1); one
     resign-floors file with both parts' lines; the cycle's resign
     calibration holds the summed counts; every game in
     games/explore_c<N>.pgn.gz with Round 0..2499 once each and no PGN left
     in the data folder; the replay window finds all four data files.
  3. A single run: the plain file names, the PGNs collected.
  4. The arena's PGNs go to games/arena_c<N>.pgn.gz.
  5. Explore simulations by cycle (400, 600 from 501, 800 from 801) reach the
     command line; a malformed schedule stops the conductor at start.
  6. Ladder: measures at 10..50, 70..150, 180..300, 350, 400; the 4 levels
     nearest the last rating; a malformed schedule stops the conductor.

Exit code 0 = all passed. usage: python tests/test_longrun_infra.py
"""
import gzip
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="longrun_infra_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_EXPLORE_CHUNK_GAMES", "CONDUCTOR_SAVE_PGN", "CONDUCTOR_RESIGN_ADAPTIVE",
        "CONDUCTOR_EXPLORE_SIMS_SCHEDULE", "CONDUCTOR_LADDER_SCHEDULE", "CONDUCTOR_LADDER_NEAREST")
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


def flag(args, name):
    return args[args.index(name) + 1]


def fake_engine(calls):
    """Writes what the engine writes, in the engine's names: per thread a data
    file and (with --save-pgn) a PGN whose Round is the game's index in the
    run; the resign floors; and its summary lines."""
    def run_engine(args, phase):
        calls.append(args)
        n, cycle = int(flag(args, "--n-games")), int(flag(args, "--cycle"))
        if args[args.index("--mode") + 1] == "arena":
            out = flag(args, "--out-dir") if "--out-dir" in args else "."
            if "--save-pgn" in args:
                for t in range(2):
                    with open(os.path.join(out, f"games_arena_thread{t}_c{cycle}.pgn"), "w") as f:
                        f.writelines(f'[Event "arena"]\n[Round "{g}"]\n\n1. e4 *\n\n' for g in range(t, n, 2))
            with open(flag(args, "--sprt-out"), "w") as f:
                json.dump(dict(wins_a=n // 2, wins_b=n // 2, draws=0), f)
            return []
        out = flag(args, "--out-dir")
        for t in range(2):
            np.savez(os.path.join(out, f"dataset_explore_thread{t}_c{cycle}.npz"), Z=np.ones(3, np.float32))
            if "--save-pgn" in args:
                with open(os.path.join(out, f"games_explore_thread{t}_c{cycle}.pgn"), "w") as f:
                    f.writelines(f'[Event "explore"]\n[Round "{g}"]\n\n1. d4 *\n\n' for g in range(t, n, 2))
        with open(os.path.join(out, f"resign_floors_c{cycle}.txt"), "w") as f:
            f.write("# resign_floor lost\n" + "-0.95 1\n" * 30 + "-0.60 0\n" * 2)
        return [f"[selfplay_engine] EXPLORE cycle={cycle} games={n} samples={n * 80} (checkmate={n // 2} resign={n // 4})",
                f"[selfplay_engine] RESIGN-CHECK cycle={cycle} games={n // 10} would_resign=20 false_resign=1",
                f"[selfplay_engine] RESIGN-FLOORS cycle={cycle} sides=32 file=x"]
    return run_engine


def games_in(path):
    with gzip.open(path, "rt") as f:
        return [int(r) for r in re.findall(r'\[Round "(\d+)"\]', f.read())]


try:
    c = load(CONDUCTOR_EXPLORE_CHUNK_GAMES=1250)
    c3 = load(CONDUCTOR_EXPLORE_CHUNK_GAMES=1000)
    c0 = load()
    check("explore_parts", (c.explore_parts(2500), c3.explore_parts(2500), c0.explore_parts(2500), c.explore_parts(900))
          == ([1250, 1250], [834, 833, 833], [2500], [900]))

    c = load(CONDUCTOR_EXPLORE_CHUNK_GAMES=1250, CONDUCTOR_SAVE_PGN=1, CONDUCTOR_RESIGN_ADAPTIVE=1)
    calls = []
    c.run_engine = fake_engine(calls)
    logged = []
    c.log.info = lambda msg, *a, **k: logged.append(str(msg))
    d = c.run_explore(10, 2500, 2, "heuristic", "")
    base = c.BASE_SEED + 9 * 100000
    check("two runs of 1250 games, the second seeded after the first's games",
          [(flag(a, "--n-games"), int(flag(a, "--base-seed"))) for a in calls]
          == [("1250", base), ("1250", base + 1250 * 1000003)])
    names = sorted(os.listdir(d))
    check("each run's data files apart, one floors file",
          names == ["dataset_explore_thread0_c10_p0.npz", "dataset_explore_thread0_c10_p1.npz",
                    "dataset_explore_thread1_c10_p0.npz", "dataset_explore_thread1_c10_p1.npz",
                    "resign_floors_c10.txt"], " ".join(names))
    floors = c.load_resign_floors(c.resign_floors_path(10))
    check("the floors of both parts", len(floors) == 64, f"{len(floors)} sides")
    entry = c.load_resign_calibration().get("10", {})
    check("calibration with the parts' counts summed",
          (entry.get("games"), entry.get("would_resign"), entry.get("false_resign")) == (250, 40, 2)
          and "next_threshold" in entry, str(entry))
    rounds = games_in(os.path.join(c.GAMES_DIR, "explore_c10.pgn.gz"))
    check("every game saved once, numbered 0..2499", sorted(rounds) == list(range(2500)), f"{len(rounds)} games")
    check("EXPLORE-TOTAL logged", any("EXPLORE-TOTAL cycle=10 games=2500 samples=200000" in m for m in logged),
          next((m for m in logged if "EXPLORE-TOTAL" in m), "none"))
    files, lo = c.collect_window_data(10)
    check("the window finds the four data files", len([f for f in files if "_c10_p" in f]) == 4)

    c1 = load(CONDUCTOR_SAVE_PGN=1)
    calls = []
    c1.run_engine = fake_engine(calls)
    d1 = c1.run_explore(11, 500, 2, "heuristic", "")
    names = sorted(os.listdir(d1))
    check("a single run keeps the old names",
          len(calls) == 1 and names == ["dataset_explore_thread0_c11.npz", "dataset_explore_thread1_c11.npz",
                                        "resign_floors_c11.txt"], " ".join(names))
    check("its games collected too", sorted(games_in(os.path.join(c1.GAMES_DIR, "explore_c11.pgn.gz"))) == list(range(500)))

    calls = []
    c1.run_engine = fake_engine(calls)
    c1.run_arena(12, 96, 2, "heuristic", "a.pt", "b.pt")
    left = [f for f in os.listdir(c1.OUT_DIR) if f.startswith("games_arena")]
    check("arena games in games/arena_c12.pgn.gz",
          sorted(games_in(os.path.join(c1.GAMES_DIR, "arena_c12.pgn.gz"))) == list(range(96)) and not left)

    cs = load(CONDUCTOR_EXPLORE_SIMS_SCHEDULE="1:400,501:600,801:800")
    calls = []
    cs.run_engine = fake_engine(calls)
    cs.run_explore(600, 100, 2, "heuristic", "")
    check("explore simulations by cycle",
          [cs.explore_sims_for(x) for x in (1, 500, 501, 800, 801, 1000)] == [400, 400, 600, 600, 800, 800]
          and flag(calls[0], "--n-simulations") == "600")
    try:
        load(CONDUCTOR_EXPLORE_SIMS_SCHEDULE="1:400,x")
        check("a malformed simulations schedule stops the conductor", False, "it loaded")
    except SystemExit as e:
        check("a malformed simulations schedule stops the conductor", "schedule" in str(e), str(e))

    cl = load(CONDUCTOR_LADDER_SCHEDULE="10:50,20:150,30:300,50", CONDUCTOR_LADDER_NEAREST=4)
    due = [x for x in range(1, 401) if cl.ladder_due(x, {})]
    check("ladder at growing intervals",
          due == [10, 20, 30, 40, 50, 70, 90, 110, 130, 150, 180, 210, 240, 270, 300, 350, 400], str(due))
    os.makedirs(cl.OUT_DIR, exist_ok=True)
    if os.path.exists(cl.LADDER_CSV):
        os.remove(cl.LADDER_CSV)
    first = cl.ladder_levels()
    picks = []
    for rating in (2500, 3100):
        with open(cl.LADDER_CSV, "w") as f:
            f.write(f"timestamp,cycle,rating,rating_low,rating_high,scores,minutes\nx,10,{rating},0,0,,1\n")
        picks.append(cl.ladder_levels())
    check("the 4 levels nearest the last rating",
          (first, picks) == ([1400, 1700, 2000, 2300], [[2000, 2300, 2600, 2900], [2300, 2600, 2900, 3190]]),
          f"{first} {picks}")
    bad = []
    for text in ("10,20:150", "10:50,20:40", "x:10"):
        try:
            load(CONDUCTOR_LADDER_SCHEDULE=text)
        except SystemExit:
            bad.append(text)
    check("a malformed ladder schedule stops the conductor", len(bad) == 3, f"stopped on {bad}")
finally:
    for v in VARS:
        os.environ.pop(v, None)
    os.chdir(repo)
    shutil.rmtree(tmp, ignore_errors=True)

print("long run infra: all passed" if not failed else f"long run infra: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
