"""Behavior test of the engine phase timeout (conductor.run_logged / run_engine).

  1. A process that outlives its limit is stopped and raises as a death by
     signal; run_engine retries it once, as a crash.
  2. The limit: ENGINE_TIMEOUT_FIRST_S before any success, then FACTOR times
     the longest success of that phase, never under MIN_S; 0 = no limit.
  3. A process that ends in time returns its lines.

Exit code 0 = all passed. usage: python tests/test_engine_timeout.py
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="engine_timeout_test_")
os.chdir(tmp)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


lines = c.run_logged([sys.executable, "-c", "print('hello'); print('world')"], timeout_s=30)
check("in time: the lines", lines == ["hello", "world"], str(lines))

t0 = time.time()
try:
    c.run_logged([sys.executable, "-c", "import time; print('start', flush=True); time.sleep(60)"], timeout_s=1.5)
    check("past the limit: stopped", False, "no exception")
except subprocess.CalledProcessError as e:
    check("past the limit: stopped, as a death by signal", e.returncode < 0 and time.time() - t0 < 30,
          f"exit {e.returncode} after {time.time() - t0:.1f} s")

c.ENGINE_TIMEOUT_FACTOR, c.ENGINE_TIMEOUT_MIN_S, c.ENGINE_TIMEOUT_FIRST_S = 3.0, 100.0, 7200.0
c._engine_longest_s.clear()
first = c.engine_timeout("EXPLORE cycle=1")
c._engine_longest_s["EXPLORE"] = 20.0
small = c.engine_timeout("EXPLORE cycle=2")
c._engine_longest_s["EXPLORE"] = 1800.0
big = c.engine_timeout("EXPLORE cycle=3")
other = c.engine_timeout("ARENA cycle=3")
c.ENGINE_TIMEOUT_FACTOR = 0.0
off = c.engine_timeout("EXPLORE cycle=4")
check("the limit", (first, small, big, other, off) == (7200.0, 100.0, 5400.0, 7200.0, 0.0),
      str((first, small, big, other, off)))

c.ENGINE_TIMEOUT_FACTOR, c.ENGINE_TIMEOUT_FIRST_S = 3.0, 1.5
c._engine_longest_s.clear()
calls = []
real = c.run_logged


def counting(args, timeout_s=0.0):
    calls.append(timeout_s)
    return real(args, timeout_s)


c.run_logged = counting
try:
    c.run_engine([sys.executable, "-c", "import time; time.sleep(60)"], "EXPLORE cycle=9")
    check("run_engine retries a stopped phase once", False, "no exception")
except subprocess.CalledProcessError:
    check("run_engine retries a stopped phase once, then raises", len(calls) == 2, f"{len(calls)} runs")

os.chdir(repo)
shutil.rmtree(tmp, ignore_errors=True)
print("\nAll engine timeout checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
