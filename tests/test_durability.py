"""Wiring test of the durable writes: what the run marks done, reuses or
deletes is forced onto the disk first (fsync/sync counted, not a power cut).

  1. mark_phase and save_run_state sync everything before writing the
     state, and the state file itself is fsynced.
  2. A training cache's arrays and manifest are fsynced before the manifest
     makes it reusable.
  3. An archive is fsynced before its source data files are removed.

Needs PyTorch (conductor.py imports train.py). Exit code 0 = all passed.
usage: python tests/test_durability.py
"""
import importlib.util
import os
import sys
import tempfile

import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="durability_test_"))
sys.path.insert(0, repo)
spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
import data_archive  # noqa: E402
import train  # noqa: E402

failed = []
events = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


real_fsync, real_sync, real_replace, real_remove = os.fsync, os.sync, os.replace, os.remove
os.fsync = lambda fd: (events.append(("fsync", os.readlink(f"/proc/self/fd/{fd}"))), real_fsync(fd))[1]
os.sync = lambda: (events.append(("sync", "")), real_sync())[1]
os.replace = lambda a, b: (events.append(("replace", os.path.abspath(b))), real_replace(a, b))[1]
os.remove = lambda p: (events.append(("remove", os.path.abspath(p))), real_remove(p))[1]


def index(kind, pred=lambda p: True):
    return next((i for i, (k, p) in enumerate(events) if k == kind and pred(p)), None)


events.clear()
c.mark_phase(1, "explore")
i_sync, i_fsync = index("sync"), index("fsync", lambda p: p.endswith("cycle_1.json.tmp"))
i_rep = index("replace", lambda p: p.endswith("cycle_1.json"))
check("phase: sync, then the state file fsynced, then renamed",
      None not in (i_sync, i_fsync, i_rep) and i_sync < i_fsync < i_rep)
events.clear()
c.save_run_state(1)
check("run state: sync before it, file fsynced",
      index("sync") is not None and index("fsync", lambda p: p.endswith("run_state.json.tmp")) is not None)

d = tempfile.mkdtemp()
f = os.path.join(d, "dataset_explore_thread0_c1.npz")
np.savez(f, X=np.zeros((4, 105, 8, 8), np.float32), PF=np.zeros((4, 64), np.float32),
         PD=np.zeros((4, 64, 64), np.float32), Z=np.zeros(4, np.float32), M=np.zeros(4, np.float32))
events.clear()
train.build_disk_replay_buffer([f], d, 1)
i_man = index("replace", lambda p: p.endswith("train_cache_files.json"))
synced = [p for k, p in events[:i_man] if k == "fsync"]
check("cache: every array and the manifest fsynced before the manifest is in place",
      i_man is not None and all(any(s.endswith(f"train_cache_{k}.npy.part") for s in synced)
                                for k in ("X", "Xlut", "PF", "PD", "Z", "M", "Q"))
      and any(s.endswith("train_cache_files.json.part") for s in synced))

dest = tempfile.mkdtemp()
events.clear()
data_archive.archive_early([d], dest)
i_rm = index("remove", lambda p: p == os.path.abspath(f))
i_arch = index("fsync", lambda p: p.endswith("dataset_explore_thread0_c1.npz.part"))
check("archive: fsynced before the data file is removed",
      None not in (i_rm, i_arch) and i_arch < i_rm and not os.path.exists(f))

print("\nAll durability checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
