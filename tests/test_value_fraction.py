"""Behavior test of the value subset (train.VALUE_FRACTION).

  1. The subset is about the requested fraction of each cycle's rows, and
     fixed: the same rows of a cycle are chosen whatever the window around it.
  2. With the default fraction every row is chosen, and value_loss is the
     plain mean cross-entropy; with a mask it is the mean over the chosen rows.
  3. ChessDataset items carry the row's mask.

Needs PyTorch. Exit code 0 = all passed. usage: python tests/test_value_fraction.py
"""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

os.environ["PLAZ_VALUE_FRACTION"] = "0.125"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


m = train.value_mask(7, 20000, 0.125)
check("about the requested fraction", abs(m.mean() - 0.125) < 0.01, f"{m.mean():.4f} of 20000 rows")
check("fixed per cycle and row", np.array_equal(m, train.value_mask(7, 20000, 0.125))
      and not np.array_equal(m, train.value_mask(8, 20000, 0.125)))
check("default fraction: every row", train.value_mask(7, 100, 1.0).all())

with tempfile.TemporaryDirectory() as tmp:
    rng = np.random.default_rng(0)
    dirs = []
    for c in (2, 3):
        d = os.path.join(tmp, f"cycle_{c}")
        os.makedirs(d)
        n = 300
        x = (rng.random((n, 105, 8, 8)) < 0.1).astype(np.float32)
        np.savez(os.path.join(d, f"dataset_explore_thread0_c{c}.npz"), X=x, PF=np.full((n, 64), 1 / 64, np.float32),
                 PD=np.full((n, 64, 64), 1 / 64, np.float32), Z=np.ones(n, np.float32), M=np.ones(n, np.float32))
        dirs.append(d)
    files = [os.path.join(d, f) for d in dirs for f in os.listdir(d) if f.endswith(".npz")]
    ds = train.ChessDataset(train.build_disk_replay_buffer(sorted(files)))
    alone = train.ChessDataset(train.build_disk_replay_buffer(sorted(f for f in files if "cycle_3" in f)))
    m3_window = ds.parts[1]["vmask"]
    m3_alone = alone.parts[0]["vmask"]
    check("same rows chosen whatever the window", np.array_equal(m3_window, m3_alone)
          and np.array_equal(m3_alone, train.value_mask(3, 300, 0.125)))
    item = ds[0]
    check("dataset items carry the mask", len(item) == 7 and float(item[5]) == float(ds.parts[0]["vmask"][0]))

logits = torch.randn(64, 3)
Z = torch.tensor(np.random.default_rng(1).choice([-1.0, -0.05, 1.0], size=64), dtype=torch.float32)
ones = torch.ones(64)
target = torch.ones(64, dtype=torch.long)
target[Z > 0.5] = 0
target[Z < -0.5] = 2
plain = F.cross_entropy(logits, target)
check("all rows: the plain mean", torch.allclose(train.value_loss(logits, Z, ones), plain, atol=1e-6))
mask = torch.zeros(64)
mask[::4] = 1
want = F.cross_entropy(logits[::4], target[::4])
check("masked: the mean over the chosen rows", torch.allclose(train.value_loss(logits, Z, mask), want, atol=1e-6))

print("\nAll value fraction checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
