"""Behavior test of conductor.run_engine: an engine phase that dies of a
signal is retried once, a normal error exit is not, and a second crash
stops the run. The engine is replaced by a stub. Needs PyTorch
(conductor.py imports train.py). Exit code 0 = all passed.
usage: python tests/test_engine_retry.py
"""
import importlib.util
import os
import subprocess
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="retry_test_"))
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def stub_with(codes):
    calls = []

    def stub(args, timeout_s=0.0):
        calls.append(args)
        code = codes[len(calls) - 1]
        if code != 0:
            raise subprocess.CalledProcessError(code, args)
        return ["ok"]
    return stub, calls


for name, codes, want_calls, want_ok in [
    ("crash then success: retried, phase completes", [-11, 0], 2, True),
    ("normal error exit: not retried", [1, 0], 1, False),
    ("two crashes: the run stops", [-11, -11], 2, False),
    ("no crash: one run", [0], 1, True),
]:
    c.run_logged, calls = stub_with(codes)
    try:
        c.run_engine(["engine"], "TEST")
        ok = True
    except subprocess.CalledProcessError:
        ok = False
    check(name, ok == want_ok and len(calls) == want_calls, f"{len(calls)} engine runs, completed={ok}")

print("\nAll engine retry checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
