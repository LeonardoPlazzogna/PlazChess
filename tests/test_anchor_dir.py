"""Behavior test of where the checkpoint-anchors live (evaluate_anchors.ANCHOR_DIR).

  1. By default in the folder the run works in (./weights/anchors), not in the
     code's folder: two runs started from the same code keep separate anchors.
  2. PLAZ_ANCHOR_DIR sets another folder.
  3. archive_checkpoint and load_registry use it: an anchor archived in one
     run's folder is not seen from another's.

Exit code 0 = all passed. usage: python tests/test_anchor_dir.py
"""
import importlib.util
import os
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load(cwd, env=None):
    os.chdir(cwd)
    if env is None:
        os.environ.pop("PLAZ_ANCHOR_DIR", None)
    else:
        os.environ["PLAZ_ANCHOR_DIR"] = env
    spec = importlib.util.spec_from_file_location(f"ea_{len(cwd)}_{env}", os.path.join(repo, "evaluate_anchors.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


with tempfile.TemporaryDirectory() as tmp:
    run_a, run_b, other = (os.path.join(tmp, n) for n in ("run_a", "run_b", "elsewhere"))
    for d in (run_a, run_b, other):
        os.makedirs(d)
    net = os.path.join(tmp, "net_jit.pt")
    with open(net, "wb") as f:
        f.write(b"not a real network")

    a = load(run_a)
    check("default: the run folder\'s weights/anchors",
          a.ANCHOR_DIR == os.path.join(run_a, "weights", "anchors") and not a.ANCHOR_DIR.startswith(repo),
          a.ANCHOR_DIR)
    a.archive_checkpoint(net, 10, 12.5, keep=2, path=a.REGISTRY)
    reg_a = a.load_registry(a.REGISTRY)
    check("archived anchor kept in that folder",
          len(reg_a) == 1 and reg_a[0].weights.startswith(run_a) and os.path.exists(reg_a[0].weights),
          f"{[(r.name, r.weights) for r in reg_a]}")

    b = load(run_b)
    check("another run does not see it", b.load_registry(b.REGISTRY) == [], b.REGISTRY)

    c = load(run_b, env=other)
    check("PLAZ_ANCHOR_DIR sets the folder", c.ANCHOR_DIR == other, c.ANCHOR_DIR)
    os.chdir(repo)
    os.environ.pop("PLAZ_ANCHOR_DIR", None)

print("\nAll anchor folder checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
