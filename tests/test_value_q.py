"""Behavior test of the search value as a value target (train.VALUE_Q_WEIGHT).

  1. value_loss with q_weight w is (1 - w) * the result's cross-entropy + w *
     the squared error against Q on the rows that have one; rows without (Q =
     -2) do not count; w = 0 is the cross-entropy alone.
  2. The training cache carries Q from the data files, and -2 for data files
     written before the engine recorded it; dataset items end with Q.

Needs PyTorch. Exit code 0 = all passed. usage: python tests/test_value_q.py
"""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


g = torch.Generator().manual_seed(3)
logits = torch.randn(32, 3, generator=g)
Z = torch.tensor(np.random.default_rng(2).choice([-1.0, -0.05, 1.0], size=32), dtype=torch.float32)
v = torch.tanh(torch.randn(32, generator=g))
Q = torch.tanh(torch.randn(32, generator=g))
Q[::5] = -2.0
ones = torch.ones(32)
target = torch.ones(32, dtype=torch.long)
target[Z > 0.5] = 0
target[Z < -0.5] = 2
ce = F.cross_entropy(logits, target)
valid = Q >= -1.0
mse = ((v[valid] - Q[valid]) ** 2).mean()
check("w = 0: the cross-entropy alone", torch.allclose(train.value_loss(logits, Z, ones, v, Q, 0.0), ce, atol=1e-6))
check("w = 0.5: half and half, rows without Q left out",
      torch.allclose(train.value_loss(logits, Z, ones, v, Q, 0.5), 0.5 * ce + 0.5 * mse, atol=1e-6))

with tempfile.TemporaryDirectory() as tmp:
    n = 40
    base = dict(X=(np.random.default_rng(0).random((n, 105, 8, 8)) < 0.1).astype(np.float32),
                PF=np.full((n, 64), 1 / 64, np.float32), PD=np.full((n, 64, 64), 1 / 64, np.float32),
                Z=np.ones(n, np.float32), M=np.ones(n, np.float32))
    q = np.linspace(-1, 1, n).astype(np.float32)
    q[:4] = -2.0
    d1, d2 = os.path.join(tmp, "cycle_1"), os.path.join(tmp, "cycle_2")
    os.makedirs(d1)
    os.makedirs(d2)
    np.savez(os.path.join(d1, "dataset_explore_thread0_c1.npz"), Q=q, **base)
    np.savez(os.path.join(d2, "dataset_explore_thread0_c2.npz"), **base)  # older data: no Q
    ds = train.ChessDataset(train.build_disk_replay_buffer(
        [os.path.join(d1, "dataset_explore_thread0_c1.npz"), os.path.join(d2, "dataset_explore_thread0_c2.npz")]))
    q1 = np.asarray(ds.parts[0]["Q"])
    q2 = np.asarray(ds.parts[1]["Q"])
    check("cache carries Q, -2 for data without it", np.array_equal(q1, q) and np.all(q2 == -2.0))
    check("dataset items end with Q", float(ds[10][6]) == float(q[10]) and float(ds[n + 3][6]) == -2.0)

print("\nAll search value target checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
