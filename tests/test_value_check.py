"""Behavior test of the per-cycle value check (value_check.py, conductor).

  1. check() gives the value error of a network on new positions and on
     cached (seen) ones as a direct computation does, and the material
     reference.
  2. The conductor runs it for the candidate of the previous cycle: new
     positions from this cycle's data, seen ones from the caches of its
     window; it logs it and returns the result; without a candidate or a
     cache it returns None.

The network is a scripted module whose value is tanh(0.2 * material).
Needs PyTorch. Exit code 0 = all passed. usage: python tests/test_value_check.py
"""
import importlib.util
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp(prefix="value_check_test_")  # removed at the end (/tmp is in RAM on the PC)
os.chdir(tmp)
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
import train  # noqa: E402
import value_check  # noqa: E402

failed = []
messages = []


class Collect(logging.Handler):
    def emit(self, record):
        messages.append(record.getMessage())


c.log.addHandler(Collect())
c.log.setLevel(logging.INFO)


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


class MaterialNet(torch.nn.Module):
    def forward(self, x):
        w = torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0, 0.0], device=x.device)  # the conductor uses the GPU when free
        own = (x[:, 0:6].sum(dim=(2, 3)) * w).sum(dim=1)
        opp = (x[:, 6:12].sum(dim=(2, 3)) * w).sum(dim=1)
        b = x.shape[0]
        return torch.zeros(b, 64), torch.zeros(b, 64, 64), torch.tanh(0.2 * (own - opp)).unsqueeze(1)


os.makedirs("weights", exist_ok=True)
net_path = os.path.abspath("weights/policy_value_net_jit.pt")
torch.jit.script(MaterialNet()).save(net_path)
rng = np.random.default_rng(5)
data = {}
for cyc in (1, 2, 3):
    d = os.path.join(c.DATA_DIR, f"cycle_{cyc}")
    os.makedirs(d, exist_ok=True)
    n = 500
    x = (rng.random((n, 105, 8, 8)) < 0.02).astype(np.float32)
    mat = value_check.material(x)
    z = np.where(rng.random(n) < 0.8, np.sign(mat + 0.5), -np.sign(mat + 0.5)).astype(np.float32)
    np.savez(os.path.join(d, f"dataset_explore_thread0_c{cyc}.npz"), X=x, PF=np.full((n, 64), 1 / 64, np.float32),
             PD=np.full((n, 64, 64), 1 / 64, np.float32), Z=z, M=np.ones(n, np.float32))
    data[cyc] = (x, z)
for cyc in (1, 2):  # their caches, as built by their trainings
    train.build_disk_replay_buffer([os.path.join(c.DATA_DIR, f"cycle_{cyc}", f"dataset_explore_thread0_c{cyc}.npz")])

# 1. check() against a direct computation (all rows: max_rows above the data)
r = value_check.check(net_path, os.path.join(c.DATA_DIR, "cycle_3"),
                      [os.path.join(c.DATA_DIR, "cycle_1", "train_cache")], device="cpu", max_rows=10 ** 6)
x3, z3 = data[3]
x1, z1 = data[1]
want_new = np.mean((np.tanh(0.2 * value_check.material(x3)) - z3) ** 2)
want_seen = np.mean((np.tanh(0.2 * value_check.material(x1)) - z1) ** 2)
check("value error on new and seen positions as computed directly",
      abs(r["mse_new"] - want_new) < 1e-3 and abs(r["mse_seen"] - want_seen) < 1e-3
      and r["rows_new"] == 500 and r["rows_seen"] == 500, f"{r}")
check("material reference", abs(r["material_new"] - value_check.material_mse(x3, z3)) < 1e-3)

# 2. through the conductor
r3 = c.value_check_cycle(3)
check("conductor: candidate of cycle 2, new = cycle 3, seen = caches of cycles 1-2",
      r3 is not None and r3["rows_new"] == 500 and r3["rows_seen"] == 1000
      and any("value check c3" in m for m in messages), f"{r3}")
os.remove(net_path)
check("no candidate: None", c.value_check_cycle(3) is None)

print("\nAll value check checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
os.chdir(repo)
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if failed else 0)
