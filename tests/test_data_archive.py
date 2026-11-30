"""Behavior test of the archive of data leaving the replay window
(conductor.prune_old_data with ARCHIVE_DATA, data_archive.py).

  1. In the background (default): prune_old_data returns with a job started;
     once it is waited for, the pruned cycles' data files are archived
     (deflated, much smaller, read back identical by np.load) with their
     resign floors, the training caches are not, the folders are removed,
     the report is in the log, and the window is untouched.
  2. Inline, and when the archive fails: the folder is kept and the failure
     is logged; the next prune archives it.
  3. Early archive of the cycle just trained: its data files are archived and
     removed, its training cache and resign floors kept, and the window then
     lists its cache manifest instead of the data files; a folder without a
     cache keeps its data files.

Needs PyTorch (conductor.py imports train.py). Exit code 0 = all passed.
usage: python tests/test_data_archive.py
"""
import importlib.util
import logging
import os
import sys
import tempfile

import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="archive_test_"))
os.environ["CONDUCTOR_ARCHIVE_DATA"] = "1"
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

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


rng = np.random.default_rng(3)
data = {}
for cyc in (1, 2, 3, 4):
    d = os.path.join(c.DATA_DIR, f"cycle_{cyc}")
    os.makedirs(d, exist_ok=True)
    x = (rng.random((40, 105, 8, 8)) < 0.05).astype(np.float32)
    pd = np.zeros((40, 64, 64), dtype=np.float32)
    pd[:, 12, 28] = 1.0
    arrays = dict(X=x, PF=np.zeros((40, 64), np.float32), PD=pd, Z=np.ones(40, np.float32), M=np.ones(40, np.float32))
    np.savez(os.path.join(d, f"dataset_explore_thread0_c{cyc}.npz"), **arrays)
    data[cyc] = arrays
    with open(os.path.join(d, f"resign_floors_c{cyc}.txt"), "w") as f:
        f.write("# resign_floor lost\n-0.95 1\n")
    np.save(os.path.join(d, "train_cache_X.npy"), np.zeros(10, np.uint8))

# 1. background
c.prune_old_data(3)
started = c._archive_job is not None
c.wait_archive_job()
ok, detail = True, []
for cyc in (1, 2):
    a = os.path.join(c.ARCHIVE_DIR, f"cycle_{cyc}")
    npz = os.path.join(a, f"dataset_explore_thread0_c{cyc}.npz")
    raw = sum(v.nbytes for v in data[cyc].values())
    with np.load(npz) as z:
        same = all(np.array_equal(z[k], v) for k, v in data[cyc].items())
    small = os.path.getsize(npz) < raw / 10
    floors = os.path.exists(os.path.join(a, f"resign_floors_c{cyc}.txt"))
    no_cache = not os.path.exists(os.path.join(a, "train_cache_X.npy"))
    gone = not os.path.exists(os.path.join(c.DATA_DIR, f"cycle_{cyc}"))
    ok = ok and same and small and floors and no_cache and gone
    detail.append(f"c{cyc}: {raw} -> {os.path.getsize(npz)} bytes, same {same}, removed {gone}")
kept = all(os.path.isdir(os.path.join(c.DATA_DIR, f"cycle_{cyc}")) for cyc in (3, 4))
reported = sum("archived cycle_" in m for m in messages) == 2
check("background: archived compressed, removed, reported, window untouched",
      started and ok and kept and reported and c._archive_job is None, "; ".join(detail))

# 2. inline, with a failure: a file where cycle_3's archive folder should go
c.ARCHIVE_BACKGROUND = False
os.makedirs(c.ARCHIVE_DIR, exist_ok=True)
blocker = os.path.join(c.ARCHIVE_DIR, "cycle_3")
open(blocker, "w").close()
c.prune_old_data(4)
check("failed archive keeps the folder and is logged",
      os.path.isdir(os.path.join(c.DATA_DIR, "cycle_3")) and any("cycle_3 failed" in m for m in messages))
os.remove(blocker)
c.prune_old_data(4)
check("next prune archives it", not os.path.exists(os.path.join(c.DATA_DIR, "cycle_3"))
      and os.path.exists(os.path.join(c.ARCHIVE_DIR, "cycle_3", "dataset_explore_thread0_c3.npz")))

# 3. early archive, background again
import train  # noqa: E402

c.ARCHIVE_BACKGROUND = True
d5 = os.path.join(c.DATA_DIR, "cycle_5")
os.makedirs(d5)
np.savez(os.path.join(d5, "dataset_explore_thread0_c5.npz"), **data[1])
with open(os.path.join(d5, "resign_floors_c5.txt"), "w") as f:
    f.write("# resign_floor lost\n-0.95 1\n")
train.build_disk_replay_buffer([os.path.join(d5, "dataset_explore_thread0_c5.npz")], d5, 5)
d6 = os.path.join(c.DATA_DIR, "cycle_6")
os.makedirs(d6)
np.savez(os.path.join(d6, "dataset_explore_thread0_c6.npz"), **data[2])  # no cache: must stay
c.prune_old_data(1, trained_cycle=5)
c.wait_archive_job()
c.prune_old_data(1, trained_cycle=6)
c.wait_archive_job()
kept5 = sorted(os.listdir(d5))
archived5 = os.path.exists(os.path.join(c.ARCHIVE_DIR, "cycle_5", "dataset_explore_thread0_c5.npz"))
files, lo = c.collect_window_data(6)
listed = sorted(os.path.relpath(f, c.DATA_DIR) for f in files)
check("early archive: data files archived and removed, cache and floors kept",
      archived5 and not any(f.endswith(".npz") for f in kept5) and "train_cache_files.json" in kept5
      and "resign_floors_c5.txt" in kept5 and os.path.exists(os.path.join(d6, "dataset_explore_thread0_c6.npz")),
      f"cycle_5 now holds {kept5}")
check("window lists the archived cycle by its cache manifest",
      os.path.join("cycle_5", "train_cache_files.json") in listed
      and os.path.join("cycle_6", "dataset_explore_thread0_c6.npz") in listed, f"{listed}")

print("\nAll data archive checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
