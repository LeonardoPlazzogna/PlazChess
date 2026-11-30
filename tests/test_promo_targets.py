"""The PP target (the piece of each promotion) in the engine's data files.
With --underpromotion, explore games with uniform priors (the material
evaluator, which promotes to every piece) and DTZ rescoring write PP[N,8,3,4]
next to X/PF/PD, and in every sample a PP row is non-zero, summing to 1,
exactly where the side to move has a pawn on its 7th rank (input plane 0, the
canonical frame) whose move to that square has mass in PF/PD; promotions show
up for both colors. Without the option the files have no PP. The archive
keeps PP as it is, and the training cache builds from files with PP.
usage: python tests/test_promo_targets.py
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
ENGINE = os.path.join(repo, "engine_cpp", "build", "selfplay_engine")
SYZYGY = os.environ.get("SYZYGY_PATH", "")  # the 3-4-5 Syzygy tables, optional
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def explore(out_dir, underpromotion, games):
    args = [ENGINE, "--mode", "explore", "--cycle", "1", "--n-games", str(games), "--n-threads", "4",
            "--backend", "material", "--base-seed", "20261027", "--max-plies", "400", "--save-pgn", "true", "--out-dir", out_dir,
            "--underpromotion", "true" if underpromotion else "false"]
    if SYZYGY and os.path.isdir(SYZYGY):
        args += ["--syzygy-path", SYZYGY, "--syzygy-rescore", "true"]
    p = subprocess.run(args, capture_output=True, text=True, timeout=3600)
    return p.returncode, p.stdout + p.stderr


def row_errors(d):
    """Wrong PP rows of one file, and its samples with a promotion by color."""
    X, PF, PD, PP = d["X"], d["PF"], d["PD"], d["PP"]
    n = X.shape[0]
    sums = PP.sum(axis=3)  # [n, 8, 3]
    wrong = 0
    promo = np.zeros(n, dtype=bool)
    for file in range(8):
        for dr in range(3):
            to_file = file + dr - 1
            if 0 <= to_file < 8:
                pawn = X[:, 0, 6, file] > 0.5
                mass = PF[:, 48 + file] * PD[:, 48 + file, 56 + to_file]
                is_promo = pawn & (mass > 1e-9)
            else:
                is_promo = np.zeros(n, dtype=bool)
            s = sums[:, file, dr]
            wrong += int(np.sum(is_promo & (np.abs(s - 1.0) > 1e-5)))
            wrong += int(np.sum(~is_promo & (s != 0.0)))
            promo |= is_promo
    white = X[:, 12, 0, 0] > 0.5  # the turn plane: the real side to move
    return wrong, int(np.sum(promo & white)), int(np.sum(promo & ~white))


# $PLAZ_TMP for the temporary folder (large files), else the system's
tmp = tempfile.mkdtemp(prefix="promo_targets_", dir=os.environ.get("PLAZ_TMP"))
try:
    on = os.path.join(tmp, "on")
    rc, log = explore(on, True, 48)
    files = sorted(glob.glob(os.path.join(on, "*.npz")))
    check("explore with the option runs", rc == 0 and len(files) > 0, f"rc {rc}, {len(files)} data files")
    shapes_ok, wrong, white, black, samples = True, 0, 0, 0, 0
    for f in files:
        with np.load(f) as d:
            n = d["X"].shape[0]
            if "PP" not in d.files or d["PP"].shape != (n, 8, 3, 4) or d["PP"].dtype != np.float32:
                shapes_ok = False
                continue
            w, a, b = row_errors(d)
            wrong, white, black, samples = wrong + w, white + a, black + b, samples + n
    check("PP[N,8,3,4] float32 in every file", shapes_ok and samples > 0, f"{samples} samples")
    check("PP rows non-zero exactly at the promotions, both colors", wrong == 0 and white > 0 and black > 0,
          f"{white} White and {black} Black samples with a promotion, {wrong} wrong rows")
    pgn = "".join(open(p).read() for p in glob.glob(os.path.join(on, "*.pgn")))
    under = sum(pgn.count(s) for s in ("=R", "=B", "=N"))
    print(f"    underpromotions played: {under} (=N {pgn.count('=N')}, =R {pgn.count('=R')}, =B {pgn.count('=B')})")

    off = os.path.join(tmp, "off")
    rc, log = explore(off, False, 12)
    off_files = sorted(glob.glob(os.path.join(off, "*.npz")))
    has_pp = [f for f in off_files if "PP" in np.load(f).files]
    check("without the option no file has PP", rc == 0 and off_files and not has_pp,
          f"{len(off_files)} files, {len(has_pp)} with PP")

    import data_archive
    arch = os.path.join(tmp, "archive")
    data_archive.archive_cycle_data(on, arch)
    same = True
    for f in files:
        with np.load(f) as a, np.load(os.path.join(arch, os.path.basename(f))) as b:
            same = same and sorted(a.files) == sorted(b.files) and np.array_equal(a["PP"], b["PP"])
    check("the archive keeps PP", same, f"{len(files)} files")

    import train
    cache_dir = os.path.join(tmp, "cache")
    os.makedirs(cache_dir)
    rows = []
    for f in files:
        dst = os.path.join(cache_dir, os.path.basename(f))
        shutil.copy2(f, dst)
        with np.load(dst) as d:
            rows.append((dst, int(d["X"].shape[0])))
    prefix = train._build_cycle_cache(cache_dir, rows)
    ok = all(os.path.exists(f"{prefix}_{k}.npy") for k in ("X", "PF", "PD", "Z", "M"))
    pf = np.load(f"{prefix}_PF.npy", mmap_mode="r")
    check("the training cache builds from files with PP", ok and pf.shape[0] == samples, f"{pf.shape[0]} rows")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("promotion targets: all passed" if not failed else f"promotion targets: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
