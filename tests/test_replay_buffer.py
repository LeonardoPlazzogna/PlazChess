"""Behavior test of train.build_disk_replay_buffer and ChessDataset: what the
training reads must be exactly the self-play samples, in order, and nothing
else.

  1. A damaged data file is skipped without leaving rows of zeros behind (an
     empty position labelled as a draw would be trained on like a real one):
     both a file that does not open and one whose X opens but PD is missing.
  2. A cache left half-written (process killed) is rebuilt, not reused.
  3. A completed cache is reused as it is.
  4. Inputs made of 0/1 planes and the engine's 50-move values are stored one
     byte per value and read back bit for bit; other values stay float32,
     also bit for bit.
  5. One cache per cycle folder: moving the window builds only the new
     cycle's cache, and batch reads (inputs) match single rows.
  6. A cycle whose data files were archived early is read from its cache,
     given its manifest instead of the data files.

Needs NumPy and PyTorch (train.py imports torch). Exit code 0 = all passed.
usage: python tests/test_replay_buffer.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train  # noqa: E402

PLANES = 105
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def write_npz(path, n, first_z, realistic=False):
    rng = np.random.default_rng(n + first_z)
    if realistic:  # 0/1 planes and plane 104 = halfmove/100 as the engine computes it
        x = (rng.random((n, PLANES, 8, 8)) < 0.1).astype(np.float32)
        hmc = rng.integers(0, 101, size=n).astype(np.float32)
        x[:, 104] = (hmc * np.float32(0.01))[:, None, None]
    else:
        x = rng.random((n, PLANES, 8, 8), dtype=np.float32) + 0.01  # no all-zero row
    pf = np.full((n, 64), 1.0 / 64, dtype=np.float32)
    pd = np.full((n, 64, 64), 1.0 / 64, dtype=np.float32)
    z = np.arange(first_z, first_z + n, dtype=np.float32)  # identifies every row
    m = np.ones(n, dtype=np.float32)
    np.savez(path, X=x, PF=pf, PD=pd, Z=z, M=m)
    return x


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


with tempfile.TemporaryDirectory() as tmp:
    good = [os.path.join(tmp, f"dataset_explore_thread{i}_c3.npz") for i in range(3)]
    xs = [write_npz(path, n, first_z=100 * (i + 1)) for i, (path, n) in enumerate(zip(good, (5, 7, 4)))]
    broken = os.path.join(tmp, "dataset_explore_thread9_c3.npz")
    with open(broken, "wb") as f:
        f.write(b"not a zip file")
    no_pd = os.path.join(tmp, "dataset_explore_thread8_c3.npz")
    np.savez(no_pd, X=np.ones((6, PLANES, 8, 8), dtype=np.float32), PF=np.ones((6, 64), dtype=np.float32),
             Z=np.ones(6, dtype=np.float32), M=np.ones(6, dtype=np.float32))

    # 1. damaged files in the middle of the list
    ds = train.ChessDataset(train.build_disk_replay_buffer([good[0], broken, good[1], no_pd, good[2]], tmp, 3))
    z = ds.column("Z")
    want = np.concatenate([np.arange(100, 105), np.arange(200, 207), np.arange(300, 304)]).astype(np.float32)
    zero_rows = int((np.abs(ds.column("X")).reshape(len(ds), -1).sum(axis=1) == 0).sum())
    check("damaged file skipped, no rows of zeros", len(ds) == 16 and zero_rows == 0 and np.array_equal(z, want),
          f"{len(ds)} rows (want 16), {zero_rows} all-zero rows, Z in order: {np.array_equal(z, want)}")
    check("non-binary inputs kept float32, bit for bit",
          ds.parts[0]["X"].dtype == np.float32 and np.array_equal(bits(ds.column("X")), bits(np.concatenate(xs))))

    # 2. half-written cache: arrays without the manifest, a .part left behind
    prefix = os.path.join(tmp, train.CACHE_NAME)
    os.remove(prefix + "_files.json")
    np.save(prefix + "_Z.npy", np.zeros(3, dtype=np.float32))
    open(prefix + "_X.npy.part", "wb").close()
    ds2 = train.ChessDataset(train.build_disk_replay_buffer(good, tmp, 4))
    leftovers = [f for f in os.listdir(tmp) if f.endswith(".part")]
    check("half-written cache rebuilt", len(ds2) == 16 and float(ds2.column("Z")[0]) == 100.0 and not leftovers,
          f"{len(ds2)} rows (want 16), first Z {float(ds2.column('Z')[0])}, {len(leftovers)} .part files left")

    # 3. completed cache reused
    before = os.path.getmtime(prefix + "_X.npy")
    again = train.build_disk_replay_buffer(good, tmp, 5)
    check("completed cache reused", again == [prefix] and os.path.getmtime(prefix + "_X.npy") == before)

with tempfile.TemporaryDirectory() as tmp:
    # 4-6. realistic data in three cycle folders
    dirs = [os.path.join(tmp, f"cycle_{c}") for c in (1, 2, 3)]
    files, xs = [], []
    for c, d in enumerate(dirs, start=1):
        os.makedirs(d)
        fs = [os.path.join(d, f"dataset_explore_thread{t}_c{c}.npz") for t in range(2)]
        xs.append([write_npz(f, 6 + t, first_z=1000 * c + 10 * t, realistic=True) for t, f in enumerate(fs)])
        files.append(fs)
    ds12 = train.ChessDataset(train.build_disk_replay_buffer(files[0] + files[1], dirs[0], 2))
    x12 = np.concatenate(xs[0] + xs[1])
    check("one-byte inputs read back bit for bit",
          all(q["X"].dtype == np.uint8 for q in ds12.parts) and np.array_equal(bits(ds12.column("X")), bits(x12)),
          f"cache dtypes {[str(q['X'].dtype) for q in ds12.parts]}")
    xsize = os.path.getsize(os.path.join(dirs[0], train.CACHE_NAME + "_X.npy"))
    check("one-byte inputs: a quarter of float32", xsize < 0.3 * x12[:13].nbytes + 1024, f"{xsize} bytes")
    c2 = os.path.join(dirs[1], train.CACHE_NAME + "_X.npy")
    t2 = os.path.getmtime(c2)
    ds23 = train.ChessDataset(train.build_disk_replay_buffer(files[1] + files[2], dirs[1], 3))
    check("window moved: only the new cycle's cache built",
          os.path.getmtime(c2) == t2 and len(ds23) == len(ds12) and os.path.exists(os.path.join(dirs[2], train.CACHE_NAME + "_files.json")))
    x23 = np.concatenate(xs[1] + xs[2])
    rows = np.sort(np.random.default_rng(0).choice(len(ds23), size=9, replace=False))
    single = np.stack([ds23[int(r)][0].numpy() for r in rows])
    check("batch reads match single rows and the data", np.array_equal(bits(ds23.inputs(rows)), bits(single))
          and np.array_equal(bits(single), bits(x23[rows])))

    # 7. data files of cycle 2 archived early: its cache alone, through the manifest
    for f in files[1]:
        os.remove(f)
    manifest = os.path.join(dirs[1], train.CACHE_NAME + "_files.json")
    ds_early = train.ChessDataset(train.build_disk_replay_buffer([manifest] + files[2], dirs[1], 4))
    check("archived cycle read from its cache alone", len(ds_early) == len(ds23)
          and np.array_equal(bits(ds_early.column("X")), bits(x23)) and train._input_planes([manifest]) == PLANES)

print("\nAll replay buffer checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
