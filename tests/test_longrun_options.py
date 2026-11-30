"""Behavior test of the conductor options of the long run.

  1. Defaults: 200 plies (cap 209), 8 policy-only plies, book 0.6
     over 12 plies, no repetition rule.
  2. CONDUCTOR_MAX_PLIES=300 gives --max-plies 300 and the cap 309;
     CONDUCTOR_OPEN_POLICY_PLIES_EXPLORE=0, CONDUCTOR_BOOK_PROB/_PLIES,
     CONDUCTOR_BOOK_FILE/_MIN_PLIES and CONDUCTOR_REPETITION_DRAW reach the
     explore engine's command line, and stay out of the arena's.
  3. PLAZ_CONTEMPT sets train.CONTEMPT (default 0.10).

Exit code 0 = all passed. usage: python tests/test_longrun_options.py
"""
import importlib.util
import os
import shutil
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="longrun_options_test_")
os.chdir(tmp)
VARS = ("CONDUCTOR_MAX_PLIES", "CONDUCTOR_OPEN_POLICY_PLIES_EXPLORE", "CONDUCTOR_BOOK_PROB", "CONDUCTOR_BOOK_PLIES",
        "CONDUCTOR_REPETITION_DRAW", "CONDUCTOR_BOOK_FILE", "CONDUCTOR_BOOK_MIN_PLIES", "PLAZ_CONTEMPT")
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


def flag(args, name):
    return args[args.index(name) + 1] if name in args else None


d = load()
a = engine_args(d)
check("defaults", (flag(a["EXPLORE"], "--max-plies"), flag(a["EXPLORE"], "--max-samples-per-game"),
                   flag(a["EXPLORE"], "--open-policy-plies"), flag(a["EXPLORE"], "--book-prob"),
                   flag(a["EXPLORE"], "--book-plies"), flag(a["EXPLORE"], "--repetition-draw"))
      == ("200", "209", "8", "0.6", "12", None), " ".join(str(x) for x in a["EXPLORE"][:0]))

n = load(CONDUCTOR_MAX_PLIES=300, CONDUCTOR_OPEN_POLICY_PLIES_EXPLORE=0, CONDUCTOR_BOOK_PROB=0.3,
         CONDUCTOR_BOOK_PLIES=16, CONDUCTOR_REPETITION_DRAW=1)
a = engine_args(n)
check("300 plies, cap 309", flag(a["EXPLORE"], "--max-plies") == "300" and flag(a["EXPLORE"], "--max-samples-per-game") == "309")
check("search from the first move, book 0.3 over 16 plies",
      flag(a["EXPLORE"], "--open-policy-plies") == "0" and flag(a["EXPLORE"], "--book-prob") == "0.3"
      and flag(a["EXPLORE"], "--book-plies") == "16")
check("repetition rule in the explore search only", flag(a["EXPLORE"], "--repetition-draw") == "True"
      and flag(a["ARENA"], "--repetition-draw") is None and flag(a["ARENA"], "--opp-repetition-draw") is None)
check("no book file, fixed book exit by default",
      flag(engine_args(load())["EXPLORE"], "--book-file") is None
      and flag(engine_args(load())["EXPLORE"], "--book-min-plies") is None)
b = load(CONDUCTOR_BOOK_FILE="/x/book.txt", CONDUCTOR_BOOK_MIN_PLIES=2)
a = engine_args(b)
check("book file and random exit reach the explore engine only",
      flag(a["EXPLORE"], "--book-file") == "/x/book.txt" and flag(a["EXPLORE"], "--book-min-plies") == "2"
      and flag(a["ARENA"], "--book-file") is None)


def load_train(**env):
    for v in VARS:
        os.environ.pop(v, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    spec = importlib.util.spec_from_file_location(f"train_{len(env)}", os.path.join(repo, "train.py"))
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    return t


check("contempt 0.10 by default, PLAZ_CONTEMPT sets it",
      load_train().CONTEMPT == 0.10 and load_train(PLAZ_CONTEMPT=0).CONTEMPT == 0.0)

os.chdir(repo)
for v in VARS:
    os.environ.pop(v, None)
shutil.rmtree(tmp, ignore_errors=True)
print("\nAll long-run option checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
