"""Archive of the self-play data leaving the replay window (see
conductor.ARCHIVE_DATA). It imports no PyTorch, so the conductor can run it
as a separate low-priority process while the arena plays.

usage: python data_archive.py DEST_ROOT [--remove] DIR... [--early] DIR...
Archives each cycle folder into DEST_ROOT/<folder name> and prints one line
per folder. --remove (the default): then removes the folder (it left the
replay window). --early: removes only the data files its training cache
already holds, and keeps the cache and the resign floors (it is still in the
window).
"""
import json
import os
import shutil
import sys
import time
import zipfile


def fsync_path(path: str):
    """Forces a file (or a folder's entries, after renames) onto the disk:
    after a power cut a renamed file can otherwise point to data that never
    left the page cache."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def archive_cycle_data(cycle_dir: str, dest_dir: str) -> tuple:
    """Copies a cycle's data files (.npz, deflated) and resign floors into
    dest_dir; the training caches are left out (rebuilt from the data if ever
    needed). Each archive is written under a temporary name, checked and
    renamed, and files already archived are kept (resume). Returns
    (bytes read, bytes written)."""
    os.makedirs(dest_dir, exist_ok=True)
    read = written = 0
    for name in sorted(os.listdir(cycle_dir)):
        src, dst = os.path.join(cycle_dir, name), os.path.join(dest_dir, name)
        if not (name.endswith(".npz") or name.startswith("resign_floors")):
            continue
        if not os.path.exists(dst):
            if name.endswith(".npz"):
                if not zipfile.is_zipfile(src):
                    continue  # unreadable, already skipped by the training: not archived
                tmp = dst + ".part"
                with zipfile.ZipFile(src) as zin, \
                        zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
                    for item in zin.infolist():
                        zout.writestr(item.filename, zin.read(item.filename))
                with zipfile.ZipFile(tmp) as z:
                    bad = z.testzip()
                if bad is not None:
                    raise RuntimeError(f"archive of {src}: {bad} does not read back")
                fsync_path(tmp)
                os.replace(tmp, dst)
            else:
                shutil.copy2(src, dst)
                fsync_path(dst)
        read += os.path.getsize(src)
        written += os.path.getsize(dst)
    fsync_path(dest_dir)  # the renames too, before any source is removed
    return read, written


def archive_and_remove(folders: list, dest_root: str, report=print) -> int:
    """Archives each folder, then removes it; a folder whose archive fails is
    kept (archived again next time). Returns the number of failures."""
    failures = 0
    for folder in folders:
        name = os.path.basename(os.path.normpath(folder))
        try:
            t0 = time.time()
            read, written = archive_cycle_data(folder, os.path.join(dest_root, name))
            shutil.rmtree(folder, ignore_errors=True)
            report(f"archived {name}: {read / 1e9:.2f} GB -> {written / 1e6:.0f} MB in {time.time() - t0:.0f} s")
        except Exception as e:
            failures += 1
            report(f"archive of {name} failed, folder kept: {e}")
    return failures


def archive_early(folders: list, dest_root: str, report=print) -> int:
    """Archives the data files of folders still in the replay window and
    removes those its training cache already holds (names and sizes in the
    cache manifest), keeping the cache and the resign floors. A folder
    without a complete cache keeps its data files. Returns the failures."""
    failures = 0
    for folder in folders:
        name = os.path.basename(os.path.normpath(folder))
        try:
            with open(os.path.join(folder, "train_cache_files.json")) as f:
                held = {fname: size for fname, size, _rows in json.load(f)["files"]}
            t0 = time.time()
            read, written = archive_cycle_data(folder, os.path.join(dest_root, name))
            removed = 0
            for fname, size in held.items():
                src = os.path.join(folder, fname)
                if (os.path.exists(src) and os.path.getsize(src) == size
                        and os.path.exists(os.path.join(dest_root, name, fname))):
                    os.remove(src)
                    removed += 1
            report(f"archived {name} early: {read / 1e9:.2f} GB -> {written / 1e6:.0f} MB in "
                   f"{time.time() - t0:.0f} s, {removed} data files removed, training cache kept")
        except Exception as e:
            failures += 1
            report(f"early archive of {name} failed, data files kept: {e}")
    return failures


if __name__ == "__main__":
    try:
        os.nice(19)  # lowest priority: the engine's search threads come first
    except OSError:
        pass
    dest, mode, lists = sys.argv[1], "--remove", {"--remove": [], "--early": []}
    for arg in sys.argv[2:]:
        if arg in lists:
            mode = arg
        else:
            lists[mode].append(arg)
    say = lambda s: print(s, flush=True)  # noqa: E731
    bad = archive_and_remove(lists["--remove"], dest, report=say) + archive_early(lists["--early"], dest, report=say)
    sys.exit(1 if bad else 0)
