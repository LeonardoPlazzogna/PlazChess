"""Behavior test of the conductor's Stockfish-scale hook (CONDUCTOR_LADDER_EVERY).

  1. Off by default, with the long run's levels and games as defaults.
  2. ladder_due: every LADDER_EVERY cycles, and not again when a resumed
     cycle already measured.
  3. run_ladder, with a stand-in for stockfish_ladder.py:
     - success: the champion, the levels, the games and the folder reach its
       command line; the rating comes back and one row per measure goes to
       ladder.csv, under a single header;
     - failure (exit code 1): None and no row; the conductor goes on;
     - past the timeout: None, and the stand-in's own child process (the
       engine or Stockfish, in the real ladder) is stopped too.

Exit code 0 = all passed. usage: python tests/test_ladder_hook.py
"""
import csv
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="ladder_hook_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_LADDER_EVERY", "CONDUCTOR_LADDER_LEVELS", "CONDUCTOR_LADDER_GAMES",
        "CONDUCTOR_LADDER_TIMEOUT_S", "FAKE_LADDER_MODE")
failed = []
loads = 0

FAKE = '''
import json, os, subprocess, sys, time
args = sys.argv[1:]
out = args[args.index("--out") + 1]
with open(os.path.join(out, "args.json"), "w") as f:
    json.dump(args, f)
mode = os.environ["FAKE_LADDER_MODE"]
if mode == "fail":
    sys.exit(1)
if mode == "hang":
    child = subprocess.Popen(["sleep", "60"])
    with open(os.path.join(out, "child.pid"), "w") as f:
        f.write(str(child.pid))
    time.sleep(60)
levels = [int(x) for x in args[args.index("--levels") + 1].split(",")]
with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump({"rating": 1820, "rating_low": 1774, "rating_high": 1866,
               "levels": [{"level": lv, "score": 0.5} for lv in levels]}, f)
'''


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


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def rows():
    if not os.path.exists("saved_games_pgn/ladder.csv"):
        return []
    with open("saved_games_pgn/ladder.csv") as f:
        return list(csv.reader(f))


try:
    fake = os.path.join(tmp, "fake_ladder.py")
    with open(fake, "w") as f:
        f.write(FAKE)

    d = load()
    check("off by default; long-run levels and games",
          (d.LADDER_EVERY, d.LADDER_LEVELS, d.LADDER_GAMES) == (0, "1400,1700,2000,2300,2600,2900,3190", 100)
          and not any(d.ladder_due(c, {}) for c in (10, 50, 100)))

    c = load(CONDUCTOR_LADDER_EVERY=10, CONDUCTOR_LADDER_LEVELS="1400,1700", CONDUCTOR_LADDER_GAMES=7,
             FAKE_LADDER_MODE="ok")
    c.LADDER_SCRIPT = fake
    check("due every 10 cycles, not again after a resume",
          [c.ladder_due(n, {}) for n in (9, 10, 11, 20)] == [False, True, False, True]
          and not c.ladder_due(10, {"ladder": {"rating": 1}}) and not c.ladder_due(10, {"ladder": {"failed": True}}))

    info = c.run_ladder(10, "/x/best_net_jit.pt")
    args = json.load(open("saved_games_pgn/ladder/c10/args.json"))
    check("success: champion, levels, games and folder on the command line",
          args[0] == "/x/best_net_jit.pt" and args[args.index("--levels") + 1] == "1400,1700"
          and args[args.index("--games") + 1] == "7"
          and args[args.index("--out") + 1] == os.path.abspath("saved_games_pgn/ladder/c10"), " ".join(args))
    check("success: the rating comes back",
          info is not None and (info["rating"], info["rating_low"], info["rating_high"], info["scores"])
          == (1820, 1774, 1866, "1400:0.500;1700:0.500"), str(info))
    c.run_ladder(20, "/x/best_net_jit.pt")
    r = rows()
    check("success: one row per measure under one header",
          len(r) == 3 and r[0][:5] == ["timestamp", "cycle", "rating", "rating_low", "rating_high"]
          and [x[1] for x in r[1:]] == ["10", "20"] and r[1][2] == "1820", str(r))

    os.environ["FAKE_LADDER_MODE"] = "fail"
    info = c.run_ladder(30, "/x/best_net_jit.pt")
    check("failure: None and no row, no exception", info is None and len(rows()) == 3)

    h = load(CONDUCTOR_LADDER_EVERY=10, CONDUCTOR_LADDER_TIMEOUT_S=2, FAKE_LADDER_MODE="hang")
    h.LADDER_SCRIPT = fake
    t0 = time.time()
    info = h.run_ladder(40, "/x/best_net_jit.pt")
    took = time.time() - t0
    pid = int(open("saved_games_pgn/ladder/c40/child.pid").read())
    for _ in range(20):
        if not alive(pid):
            break
        time.sleep(0.1)
    check("timeout: None after ~2 s, and the child process is stopped too",
          info is None and took < 10 and not alive(pid), f"{took:.1f} s, child alive: {alive(pid)}")
finally:
    for v in VARS:
        os.environ.pop(v, None)
    os.chdir(repo)
    shutil.rmtree(tmp, ignore_errors=True)

print("ladder hook: all passed" if not failed else f"ladder hook: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
