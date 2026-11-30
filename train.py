import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
import os
import csv
import json
import zipfile

from model import PolicyValueNet

# Contempt (draw aversion) in the deployed model's WDL value:
# value = P(win) - P(loss) - CONTEMPT*P(draw), for the side to move of every
# evaluated position. 0.0 = neutral. It reaches training only through
# PLAZ_VALUE_Q_WEIGHT (the scalar value is fit to the search's Q); otherwise
# it is the value the MCTS uses. PLAZ_CONTEMPT sets it.
CONTEMPT = float(os.environ.get("PLAZ_CONTEMPT", "0.10"))

# Residual blocks of the network's trunk (PLAZ_BLOCKS). A checkpoint with
# another number of blocks stops the training (check_same_blocks).
N_BLOCKS = int(os.environ.get("PLAZ_BLOCKS", "10"))

# Which weights play explore and arena: "ema" (the exponential moving average,
# default) or "raw" (the weights at the end of the cycle). Either way the
# exported network gets BatchNorm statistics measured for its own weights
# (see recalibrate_bn).
EXPORT_WEIGHTS = os.environ.get("PLAZ_EXPORT_WEIGHTS", "ema")
# EMA decay per optimizer step. A cycle is about 120 steps (one epoch of a
# ~500k-position window at batch 4096), so the horizon 1/(1-decay) is
# 200 steps = about 1.6 cycles at 0.995; 0.999 would be about 8 cycles.
EMA_DECAY = float(os.environ.get("PLAZ_EMA_DECAY", "0.995"))
# Fraction of the positions the value head is trained on (the policy and the
# moves-left head use them all). The subset is fixed per position (a hash of
# its cycle and row), so training sees the same subset every time; 1.0 =
# every position.
VALUE_FRACTION = float(os.environ.get("PLAZ_VALUE_FRACTION", "1.0"))
# Weight of the search's value as a value target: the value loss is
# (1 - w) * the WDL cross-entropy on the game result Z (on the VALUE_FRACTION
# subset) + w * the squared error of the scalar value against Q, the search's
# value of the position (engine data column Q, -2 where none: those rows use
# Z alone). 0 = Z alone.
VALUE_Q_WEIGHT = float(os.environ.get("PLAZ_VALUE_Q_WEIGHT", "0.0"))
# Underpromotions (PLAZ_UNDERPROMOTION=1, with the engine's --underpromotion):
# the network has the promotion head (model.py), a 4th output in the export,
# trained on the data's PP target (the piece of each promotion) with weight
# PLAZ_PROMO_WEIGHT. A checkpoint with or without the head that the network
# does not match stops the training (check_same_head).
UNDERPROMOTION = os.environ.get("PLAZ_UNDERPROMOTION", "0") == "1"
PROMO_WEIGHT = float(os.environ.get("PLAZ_PROMO_WEIGHT", "1.0"))


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def value_mask(cycle: int, rows: int, fraction: float) -> np.ndarray:
    """Which rows of a cycle's cache the value head is trained on: a fixed
    pseudo-random subset of about fraction of them."""
    if fraction >= 1.0:
        return np.ones(rows, dtype=bool)
    keys = (np.uint64(cycle) << np.uint64(32)) | np.arange(rows, dtype=np.uint64)
    u = (_splitmix64(keys) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    return u < fraction


def value_loss(wdl_logits: torch.Tensor, Z: torch.Tensor, mask: torch.Tensor,
               v: torch.Tensor = None, Q: torch.Tensor = None, q_weight: float = 0.0) -> torch.Tensor:
    """WDL cross-entropy averaged over the positions of mask (all = the mean);
    with q_weight > 0, mixed with the squared error of the scalar value v
    against the search value Q on the rows that have one (Q >= -1)."""
    wdl_target = torch.ones_like(Z, dtype=torch.long)  # default: draw (1)
    wdl_target[Z > 0.5] = 0   # win
    wdl_target[Z < -0.5] = 2  # loss
    ce = F.cross_entropy(wdl_logits.float(), wdl_target, reduction="none")
    w = mask.to(ce.dtype)
    ce_term = (ce * w).sum() / w.sum().clamp(min=1.0)
    if q_weight <= 0.0 or v is None or Q is None:
        return ce_term
    valid = (Q >= -1.0).to(ce.dtype)
    q_term = (((v.float() - Q.float()) ** 2) * valid).sum() / valid.sum().clamp(min=1.0)
    return (1.0 - q_weight) * ce_term + q_weight * q_term


def promo_loss(promo_logits: torch.Tensor, PP: torch.Tensor, PF: torch.Tensor, PD: torch.Tensor) -> torch.Tensor:
    """Per position: the cross-entropy of the promotion head [B,8,3,4]
    against the PP target, over the rows a promotion is in (a PP row sums to
    1 there, 0 elsewhere), each weighted by the probability of its move's
    (from, to) cell, PF[from] * PD[from, to] in the canonical frame (from =
    48 + file, to = 56 + file + direction - 1). Added to the from and to
    cross-entropies it gives the cross-entropy of the whole move
    distribution, the four pieces of a promotion being four moves."""
    log_p = torch.log_softmax(promo_logits.float(), dim=3)
    ce = -(PP * log_p).sum(dim=3)  # [B, 8, 3]
    files = torch.arange(8, device=PP.device)
    from_sq = 48 + files                                                       # [8]
    to_sq = 56 + files[:, None] + torch.arange(3, device=PP.device)[None, :] - 1  # [8, 3]
    on_board = ((to_sq >= 56) & (to_sq <= 63)).to(ce.dtype)
    cell = PF[:, from_sq][:, :, None] * PD[:, from_sq[:, None], to_sq.clamp(56, 63)]  # [B, 8, 3]
    return (cell * on_board * ce).sum(dim=(1, 2))


def restore_ema(ema_model, ema_state: dict) -> int:
    """Loads saved EMA weights into an AveragedModel and marks it as already
    averaged (n_averaged > 0), so that update_parameters() keeps averaging
    instead of copying the raw weights. Returns the number of tensors
    restored."""
    target = ema_model.module.state_dict() if hasattr(ema_model, "module") else ema_model.state_dict()
    restored = 0
    for k, v in ema_state.items():
        if k in target:
            target[k].copy_(v)
            restored += 1
    if restored:
        ema_model.n_averaged.fill_(1)
    return restored

def _strip_compiled_prefix(sd: dict) -> dict:
    """Strip _orig_mod. prefix added by torch.compile's state_dict()."""
    if sd and any(k.startswith("_orig_mod.") for k in sd):
        return {k[len("_orig_mod."):]: v for k, v in sd.items()}
    return sd

def _npy_shape(f) -> tuple:
    """Shape from the header of an open .npy stream, with NumPy's public
    readers."""
    ver = np.lib.format.read_magic(f)
    read = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    shape, _fortran, _dtype = read(f)
    return shape


def _peek_npz_planes(npz_path: str, key: str = "X") -> int:
    """Reads ONLY the header of key.npy inside the .npz to get the number
    of planes (X.shape[1]) without loading the whole array. Falls back to a
    full load."""
    try:
        with zipfile.ZipFile(npz_path) as z:
            with z.open(f"{key}.npy") as f:
                shape = _npy_shape(f)
        return int(shape[1])
    except Exception:
        with np.load(npz_path) as d:
            return int(d[key].shape[1])

CACHE_NAME = "train_cache"  # per-cycle training cache files, in each cycle folder


def _fsync_path(path: str):
    """Forces a file, or a folder's entries after renames, onto the disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _npz_has(path: str, key: str) -> bool:
    """Whether a data file holds the array key (from its member names)."""
    with zipfile.ZipFile(path) as z:
        return f"{key}.npy" in z.namelist()


def _npz_rows(path: str) -> int:
    """Rows of a data file, from the X header only, after checking that it
    holds every array the training needs; raises if it does not."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        missing = {"X.npy", "PF.npy", "PD.npy", "Z.npy"} - names
        if missing:
            raise KeyError(f"missing arrays {sorted(missing)}")
        try:
            with z.open("X.npy") as f:
                return int(_npy_shape(f)[0])
        except ValueError:  # a header version the public readers do not know
            pass
    with np.load(path) as d:
        return int(d["X"].shape[0])


def _encode_codes(x: np.ndarray, lut: np.ndarray, lut_set: np.ndarray):
    """One-byte codes of x, with the cycle's table of the exact float32 value of
    each code (updated in place), or None when a byte cannot represent x bit
    for bit. Code = round(100 * x): the input planes are 0/1 except the
    50-move counter, halfmove_clock/100; the table keeps the engine's own
    float32 values."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    k = np.rint(x.astype(np.float64) * 100.0)
    if k.size and (k.min() < 0 or k.max() > 255):
        return None
    codes = k.astype(np.uint8)
    vals = np.zeros(256, dtype=np.float32)
    vals[codes.ravel()] = x.ravel()
    used = np.zeros(256, dtype=bool)
    used[codes.ravel()] = True
    if (used & lut_set & (vals.view(np.uint32) != lut.view(np.uint32))).any():
        return None
    lut[used] = vals[used]
    lut_set |= used
    if not np.array_equal(lut[codes].view(np.uint32), x.view(np.uint32)):
        return None
    return codes


def _build_cycle_cache(folder: str, files: list) -> str:
    """Training cache of one cycle folder from its readable data files
    [(path, rows)], built once and reused while the same files are there.
    Returns its prefix."""
    prefix = os.path.join(folder, CACHE_NAME)
    paths = {k: f"{prefix}_{k}.npy" for k in ("X", "Xlut", "PF", "PD", "Z", "M", "Q", "PP")}
    manifest = f"{prefix}_files.json"
    want = [[os.path.basename(p), os.path.getsize(p), n] for p, n in files]
    # PP (the piece of each promotion) only from data written with
    # --underpromotion; a file of the cycle without it gets zero rows
    has_pp = any(_npz_has(p, "PP") for p, _ in files)
    try:
        with open(manifest) as f:
            if (json.load(f)["files"] == want and all(os.path.exists(paths[k]) for k in ("X", "PF", "PD", "Z", "M"))
                    and (not has_pp or os.path.exists(paths["PP"]))):
                return prefix
    except (OSError, ValueError, KeyError):
        pass
    for q in list(paths.values()) + [manifest]:  # stale or half-written cache
        for r in (q, q + ".part"):
            if os.path.exists(r):
                os.remove(r)
    total = sum(n for _, n in files)
    with np.load(files[0][0]) as d:
        n_planes = int(d["X"].shape[1])
    for mode in ("u8", "f32"):
        part = {k: v + ".part" for k, v in paths.items()}
        X_fp = np.lib.format.open_memmap(part["X"], mode="w+", dtype=np.uint8 if mode == "u8" else np.float32,
                                         shape=(total, n_planes, 8, 8))
        PF_fp = np.lib.format.open_memmap(part["PF"], mode="w+", dtype=np.float32, shape=(total, 64))
        PD_fp = np.lib.format.open_memmap(part["PD"], mode="w+", dtype=np.float16, shape=(total, 64, 64))
        Z_fp = np.lib.format.open_memmap(part["Z"], mode="w+", dtype=np.float32, shape=(total,))
        M_fp = np.lib.format.open_memmap(part["M"], mode="w+", dtype=np.float32, shape=(total,))
        Q_fp = np.lib.format.open_memmap(part["Q"], mode="w+", dtype=np.float32, shape=(total,))
        PP_fp = (np.lib.format.open_memmap(part["PP"], mode="w+", dtype=np.float32, shape=(total, 8, 3, 4))
                 if has_pp else None)
        lut = np.zeros(256, dtype=np.float32)
        lut_set = np.zeros(256, dtype=bool)
        idx, exact = 0, True
        for p, n in files:
            try:
                with np.load(p) as d:
                    if mode == "u8":
                        codes = _encode_codes(d["X"], lut, lut_set)
                        if codes is None:
                            exact = False
                            break
                        X_fp[idx:idx + n] = codes
                    else:
                        X_fp[idx:idx + n] = d["X"]
                    PF_fp[idx:idx + n] = d["PF"]
                    PD_fp[idx:idx + n] = d["PD"].astype(np.float16)
                    z = d["Z"]
                    if z.ndim == 2 and z.shape[1] == 1:
                        z = z[:, 0]
                    Z_fp[idx:idx + n] = z
                    # moves-left target (0 where the data has none)
                    M_fp[idx:idx + n] = d["M"] if "M" in d.files else 0.0
                    Q_fp[idx:idx + n] = d["Q"] if "Q" in d.files else -2.0  # -2: no search value
                    if PP_fp is not None:
                        PP_fp[idx:idx + n] = d["PP"] if "PP" in d.files else 0.0  # 0: no promotion
            except Exception as e:
                raise RuntimeError(f"data file {p} became unreadable while building the replay buffer: {e}") from e
            idx += n
        X_fp.flush(); PF_fp.flush(); PD_fp.flush(); Z_fp.flush(); M_fp.flush(); Q_fp.flush()
        if PP_fp is not None:
            PP_fp.flush()
        del X_fp, PF_fp, PD_fp, Z_fp, M_fp, Q_fp, PP_fp
        if not exact:  # a value a byte cannot hold: this cycle keeps float32 inputs
            for q in part.values():
                if os.path.exists(q):
                    os.remove(q)
            continue
        if idx != total:
            raise RuntimeError(f"replay buffer filled {idx} of {total} rows")
        keys = ["X", "PF", "PD", "Z", "M", "Q"] + (["PP"] if has_pp else [])
        if mode == "u8":
            with open(part["Xlut"], "wb") as f:
                np.save(f, lut)
            keys.append("Xlut")
        # On disk before the manifest that makes the cache reusable: a cache
        # whose manifest survived a power cut but whose arrays did not would
        # be trained on as zeros.
        for k in keys:
            _fsync_path(part[k])
            os.replace(part[k], paths[k])
        with open(manifest + ".part", "w") as f:
            json.dump({"files": want, "rows": total, "x": mode}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(manifest + ".part", manifest)
        _fsync_path(folder)
        return prefix
    raise RuntimeError("unreachable: the float32 cache always represents the data")


def build_disk_replay_buffer(npz_paths: list, out_dir: str = None, cycle: int = 0) -> list:
    """
    The training data of the replay window, on disk, as one cache per cycle
    folder: returns their prefixes, in the order the folders first appear in
    npz_paths (out_dir and cycle are kept for the callers, unused).

    Each cycle's cache is built once, when the cycle enters the window, and
    deleted with its folder. The inputs take one byte per value with a table
    of the exact float32 values when a byte represents them bit for bit
    (checked file by file; float32 otherwise). Files that do not open or lack
    an array are skipped with a warning; a counted file that fails while being
    copied stops the training with an error. A cache is reused only if it was
    completed: arrays written under temporary names and renamed at the end,
    then a manifest of the files it holds.
    """
    groups, order, cached = {}, [], set()
    for p in npz_paths:
        if not os.path.exists(p):
            continue
        if os.path.basename(p) == CACHE_NAME + "_files.json":
            # a cycle whose data files are already archived: its cache only
            folder = os.path.dirname(os.path.abspath(p))
            if folder not in cached and folder not in groups:
                order.append(folder)
            cached.add(folder)
            continue
        try:
            n = _npz_rows(p)
        except Exception as e:
            print(f"[train] WARNING: skipping unreadable data file {p}: {e}")
            continue
        if n == 0:
            continue
        folder = os.path.dirname(os.path.abspath(p))
        if folder not in groups:
            groups[folder] = []
            order.append(folder)
        groups[folder].append((p, n))
    if not order:
        raise RuntimeError("No data found in provided .npz files.")
    prefixes = []
    for folder in order:
        if folder in groups:
            prefixes.append(_build_cycle_cache(folder, groups[folder]))
        elif _cache_complete(folder):
            prefixes.append(os.path.join(folder, CACHE_NAME))
        else:
            print(f"[train] WARNING: {folder} has neither data files nor a complete training cache: skipped")
    if not prefixes:
        raise RuntimeError("No data found in provided .npz files.")
    return prefixes


def _cache_complete(folder: str) -> bool:
    """True if the folder holds a finished training cache (its manifest and
    every array), e.g. a cycle whose data files were archived early."""
    prefix = os.path.join(folder, CACHE_NAME)
    try:
        with open(prefix + "_files.json") as f:
            json.load(f)["files"]
    except (OSError, ValueError, KeyError):
        return False
    return all(os.path.exists(f"{prefix}_{k}.npy") for k in ("X", "PF", "PD", "Z", "M"))


def _input_planes(data_files: list) -> int:
    """Input planes of the network, from the first data file, or from a
    training cache when the window's data files are all archived."""
    for p in data_files:
        if p.endswith(".npz"):
            return _peek_npz_planes(p)
    for p in data_files:
        if os.path.basename(p) == CACHE_NAME + "_files.json":
            x = np.load(os.path.join(os.path.dirname(p), CACHE_NAME + "_X.npy"), mmap_mode="r")
            return int(x.shape[1])
    raise RuntimeError("no data file or training cache to read the input planes from")

# ----------------------------
# Dataset (Memory Optimized)
# ----------------------------
class ChessDataset(Dataset):
    """
    Memory-safe loader over the per-cycle training caches: rows are read
    from disk one at a time (memory-mapped), the inputs decoded from their
    one-byte codes when the cache has a table of values.
    """
    def __init__(self, prefixes):
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        self.parts = []
        for i, p in enumerate(prefixes):
            part = {k: np.load(f"{p}_{k}.npy", mmap_mode='r') for k in ("X", "PF", "PD", "Z", "M")}
            lut_path = f"{p}_Xlut.npy"
            part["lut"] = np.load(lut_path) if os.path.exists(lut_path) else None
            folder = os.path.basename(os.path.dirname(os.path.abspath(p)))
            cycle = int(folder.split("_")[1]) if folder.startswith("cycle_") and folder[6:].isdigit() else i
            part["vmask"] = value_mask(cycle, len(part["Z"]), VALUE_FRACTION)
            q_path = f"{p}_Q.npy"  # the search's value
            part["Q"] = np.load(q_path, mmap_mode='r') if os.path.exists(q_path) else None
            pp_path = f"{p}_PP.npy"  # only in caches of data written with --underpromotion
            part["PP"] = np.load(pp_path, mmap_mode='r') if os.path.exists(pp_path) else None
            self.parts.append(part)
        self.starts = np.cumsum([0] + [len(q["Z"]) for q in self.parts])
        self.length = int(self.starts[-1])
        self.n_planes = int(self.parts[0]["X"].shape[1])  # number of input planes
        # Items end with PP when any cycle of the window has it (zeros for the
        # others).
        self.has_pp = any(q["PP"] is not None for q in self.parts)

    def __len__(self):
        return self.length

    @staticmethod
    def _x(part, rows):
        x = part["X"][rows]
        return part["lut"][x] if part["lut"] is not None else np.asarray(x, dtype=np.float32)

    def __getitem__(self, idx):
        s = int(np.searchsorted(self.starts, idx, side="right")) - 1
        part, i = self.parts[s], int(idx) - int(self.starts[s])
        # np.array(...) forces NumPy to PHYSICALLY load only this specific row from disk
        return (
            torch.from_numpy(np.array(self._x(part, i))).float(),
            torch.from_numpy(np.array(part["PF"][i])).float(),
            torch.from_numpy(np.array(part["PD"][i])).float(), # Convert float16 to float32 here
            torch.tensor(part["Z"][i], dtype=torch.float32),
            torch.tensor(part["M"][i], dtype=torch.float32),
            torch.tensor(float(part["vmask"][i]), dtype=torch.float32),  # value loss on this row?
            torch.tensor(float(part["Q"][i]) if part["Q"] is not None else -2.0, dtype=torch.float32),
        ) + ((torch.from_numpy(np.array(part["PP"][i])).float() if part["PP"] is not None
              else torch.zeros(8, 3, 4),) if self.has_pp else ())

    def inputs(self, rows) -> np.ndarray:
        """Decoded float32 inputs of the given rows (sorted), one read per cycle."""
        rows = np.asarray(rows)
        seg = np.searchsorted(self.starts, rows, side="right") - 1
        out = [self._x(self.parts[s], rows[seg == s] - self.starts[s]) for s in np.unique(seg)]
        return out[0] if len(out) == 1 else np.concatenate(out)

    def column(self, name: str) -> np.ndarray:
        """A whole array (X decoded, PF, PD, Z or M) over every cycle, in order."""
        if name == "X":
            return np.concatenate([self._x(q, slice(None)) for q in self.parts])
        return np.concatenate([np.asarray(q[name]) for q in self.parts])

@torch.no_grad()
def _sharpen_probs(p: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha is None or abs(alpha - 1.0) < 1e-8:
        return p
    q = torch.clamp(p, min=1e-12) ** alpha
    q = q / (q.sum(dim=-1, keepdim=True) + 1e-12)
    return q

@torch.no_grad()
def recalibrate_bn(net: nn.Module, dataset: Dataset, device: str,
                   n_samples: int = 65536, batch_size: int = 1024) -> int:
    """Recompute the BatchNorm running statistics of net on a uniform random
    sample of the replay window (cumulative average, like
    torch.optim.swa_utils.update_bn), for the weights net has: AveragedModel
    averages only the weights and copies the BatchNorm statistics of the raw
    model. Returns the number of positions used."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    n = min(n_samples, len(dataset))
    gen = torch.Generator().manual_seed(len(dataset))
    idx = torch.randperm(len(dataset), generator=gen)[:n]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all the batches
    was_training = net.training
    net.train()
    # Each batch is a consecutive slice of the random permutation, so a mix of
    # the whole window (batches of nearby positions would make the averaged
    # per-batch variances underestimate the real variance). Sorting the rows
    # inside a batch changes only the read order on the memory-mapped buffer,
    # not what the batch holds. Read here, without DataLoader workers: workers
    # forked after torch.compile has built its kernels try to unload them on
    # exit and fill the log with Triton CUDA errors.
    batch_inputs = getattr(dataset, "inputs", None)  # ChessDataset: decoded rows, one read per cycle
    for i in range(0, n, batch_size):
        rows = idx[i:i + batch_size].sort().values.numpy()
        if batch_inputs is not None:
            xb = torch.from_numpy(np.ascontiguousarray(batch_inputs(rows), dtype=np.float32))
        else:
            xb = torch.stack([dataset[int(r)][0] for r in rows])
        net(xb.to(device, non_blocking=True))
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum
    net.train(was_training)
    return n

def train_one_epoch(net: nn.Module, loader: DataLoader, optimizer: optim.Optimizer,
                    device: str = "cpu", grad_clip: float = 1.0,
                    ema_model: AveragedModel | None = None, sharpen_alpha: float = 1.0,
                    scaler=None) -> tuple:
    net.train()
    total_loss = 0.0
    total_pol_loss = 0.0
    total_val_loss = 0.0
    total_grad_norm = 0.0
    total_promo_loss = 0.0
    batches = 0
    huber = nn.SmoothL1Loss(reduction="mean")
    use_amp = scaler is not None and device != "cpu"

    for batch in loader:
        X, PF, PD, Z, M, VM, Q = batch[:7]
        X, PF, PD, Z, M, VM, Q = (X.to(device, non_blocking=True), PF.to(device, non_blocking=True),
                                  PD.to(device, non_blocking=True), Z.to(device, non_blocking=True),
                                  M.to(device, non_blocking=True), VM.to(device, non_blocking=True),
                                  Q.to(device, non_blocking=True))
        PP = batch[7].to(device, non_blocking=True) if len(batch) > 7 else None  # data with underpromotions

        with torch.cuda.amp.autocast(enabled=use_amp):
            # extended forward -> (from, delta, scalar_value, wdl_logits, moves_left[, promo]).
            out = net(X, return_aux=True)
            from_logits, delta_logits, v, wdl_logits, moves_left = out[:5]
            promo_logits = out[5] if len(out) > 5 else None
            v = v.squeeze(1)
            moves_left = moves_left.squeeze(1)

            log_p_from  = torch.log_softmax(from_logits, dim=1)
            log_p_delta = torch.log_softmax(delta_logits, dim=2)

            with torch.no_grad():
                PF_tgt = _sharpen_probs(PF, alpha=sharpen_alpha)
                PD_tgt = _sharpen_probs(PD, alpha=sharpen_alpha)

            loss_from = -(PF_tgt * log_p_from).sum(dim=1)
            ce_rows = -(PD_tgt * log_p_delta).sum(dim=2)
            loss_delta = (PF_tgt * ce_rows).sum(dim=1)

            # The piece of a promotion (promotion head, data with PP): its
            # part of the move distribution's cross-entropy (see promo_loss).
            loss_promo = None
            if promo_logits is not None and PP is not None and PROMO_WEIGHT > 0.0:
                loss_promo = promo_loss(promo_logits, PP, PF_tgt, PD_tgt)
                loss_policy = (loss_from + loss_delta + PROMO_WEIGHT * loss_promo).mean()
            else:
                loss_policy = (loss_from + loss_delta).mean()

            # --- Value as WDL (cross-entropy) ---
            # WDL target derived from Z (relative to the side to move): Z=+1 win
            # (class 0), Z=-1 loss (class 2), otherwise draw (class 1; for a
            # draw Z = -draw_penalty, |Z| < 0.5). Only on the rows of the value
            # subset (VALUE_FRACTION; all of them by default).
            loss_value = value_loss(wdl_logits, Z, VM, v, Q, VALUE_Q_WEIGHT)

            # --- Moves-Left Head (moves-left target normalized to /100) ---
            # M can be 0 on legacy datasets without the field (zero-padded): in
            # that case the target is 0 and the loss stays small, without
            # breaking training.
            loss_mlh = huber(moves_left, M / 100.0)

            loss = loss_policy + 1.0 * loss_value + 0.1 * loss_mlh

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            scaler.scale(loss).backward()
            grad_norm = 0.0
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm = nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip).item()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = 0.0
            if grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip).item()
            optimizer.step()

        if ema_model is not None:
            ema_model.update_parameters(net)

        bs = X.size(0)
        total_loss += float(loss.item()) * bs
        total_pol_loss += float(loss_policy.item()) * bs
        total_val_loss += float(loss_value.item()) * bs
        if loss_promo is not None:
            total_promo_loss += float(loss_promo.mean().item()) * bs
        total_grad_norm += grad_norm
        batches += 1

    n = len(loader.dataset)
    # Return a tuple with all the metrics; the last, the promotion loss (in the
    # policy loss already), is 0 without the promotion head or PP.
    return (total_loss / n, total_pol_loss / n, total_val_loss / n, total_grad_norm / max(1, batches),
            total_promo_loss / n)

def trunk_blocks(state_dict) -> int:
    """Residual blocks in a state dict (keys trunk.<i>....); 0 if none."""
    idx = {int(k.split(".")[1]) for k in state_dict if k.startswith("trunk.") and k.split(".")[1].isdigit()}
    return max(idx) + 1 if idx else 0


def check_same_blocks(state_dict, path: str) -> None:
    """Stops when the weights at path have another number of residual blocks
    than N_BLOCKS."""
    n = trunk_blocks(state_dict)
    if n and n != N_BLOCKS:
        raise SystemExit(f"[Train] {path} has {n} residual blocks, this network {N_BLOCKS} "
                         f"(PLAZ_BLOCKS): not training over it")


def check_same_head(state_dict, path: str) -> None:
    """Stops when the weights at path have the promotion head and this
    network not, or the other way round (PLAZ_UNDERPROMOTION): a strict load
    would fail and the training go on from fresh weights, a loose one would
    drop the head or start it from scratch in a trained network."""
    has = any(k.startswith("promo_head.") for k in state_dict)
    if has != UNDERPROMOTION:
        raise SystemExit(f"[Train] {path} has {'the' if has else 'no'} promotion head, this network "
                         f"{'has' if UNDERPROMOTION else 'not'} (PLAZ_UNDERPROMOTION): not training over it")


def run_training_cycle(data_files: list, weights_path: str, epochs: int, batch_size: int, base_lr: float, device: str, current_cycle: int) -> bool:
    if not data_files:
        print("[Train] No dataset found.")
        return False

    data_files.sort()
    print(f"[Train] Using device: {device} for Cycle {current_cycle}")

    import torch
    torch.backends.cudnn.benchmark = True   # picks the optimal cuDNN kernel for a fixed shape
    torch.set_float32_matmul_precision("high")  # TF32 on recent GPUs

    # Number of input planes from the data, as the C++ encoder produces them.
    in_planes = _input_planes(data_files)
    net = PolicyValueNet(in_planes=in_planes, contempt=CONTEMPT, n_blocks=N_BLOCKS,
                         **({"promo_head": True} if UNDERPROMOTION else {})).to(device)

    # 1. Load historical weights (if they exist)
    checkpoint_path = weights_path.replace(".pt", "_checkpoint.pt")
    if os.path.exists(checkpoint_path):
        try:
            print(f"[Train] Resuming full checkpoint from {checkpoint_path}...")
            ckpt = torch.load(checkpoint_path, map_location=device)
            sd = _strip_compiled_prefix(ckpt.get('model_state_dict', ckpt))
            check_same_blocks(sd, checkpoint_path)
            check_same_head(sd, checkpoint_path)
            net.load_state_dict(sd)
        except Exception as e:
            print(f"[Warn] Could not load checkpoint: {e}")
    elif os.path.exists(weights_path):
        try:
            print(f"[Train] Loading previous raw weights from {weights_path}...")
            sd = _strip_compiled_prefix(torch.load(weights_path, map_location=device))
            check_same_blocks(sd, weights_path)
            check_same_head(sd, weights_path)
            net.load_state_dict(sd, strict=False)
        except Exception as e:
            print(f"[Warn] Could not load weights: {e}")

    # 2. Optimizer and EMA
    opt = optim.AdamW(net.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=1e-4)
    ema_decay = EMA_DECAY
    ema_model = AveragedModel(net._orig_mod if hasattr(net, '_orig_mod') else net,
                            avg_fn=lambda avg, p, n: avg * ema_decay + p * (1.0 - ema_decay))

    # Restore optimizer and EMA state if present
    if os.path.exists(checkpoint_path):
        try:
            if 'optimizer_state_dict' in ckpt:
                opt.load_state_dict(ckpt['optimizer_state_dict'])
                # Force the new cycle's LR on the optimizer state
                for param_group in opt.param_groups:
                    param_group['lr'] = base_lr
                    if 'initial_lr' in param_group:
                        param_group['initial_lr'] = base_lr
            print(f"[Train] Restored AdamW state with new LR={base_lr:.2e}")
            if 'ema_state_dict' in ckpt:
                n = restore_ema(ema_model, ckpt['ema_state_dict'])
                print(f"[Train] Restored EMA ({n} tensors), decay {ema_decay}")
        except Exception as e:
            print(f"[Warn] Could not restore the optimizer/EMA state: {e}")

    # 3. Disk mapping and Dataloader
    out_dir = os.path.dirname(data_files[0]) if data_files else "."
    prefix = build_disk_replay_buffer(data_files, out_dir, current_cycle)

    dataset = ChessDataset(prefix)
    sampler = ChunkedRandomSampler(dataset, chunk_size=100000)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=(device == "cuda"),
        persistent_workers=True
    )

    print(f"[train] Disk Replay Buffer ready: {len(dataset)} mapped samples.")

    # 4. Schedulers
    warmup_epochs = epochs // 5

    if warmup_epochs > 0:
        # With more epochs, use Warmup + Cosine
        scheduler_warmup = optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warmup_epochs)
        scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs))
        scheduler = optim.lr_scheduler.SequentialLR(opt, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])
    else:
        # With only 1 epoch, use ONLY CosineAnnealing
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if device != "cpu" and hasattr(torch, "compile"):
        try:
            net = torch.compile(net, mode="max-autotune", fullgraph=False)
            print("[Train] torch.compile enabled (max-autotune)")
        except Exception as e:
            print(f"[Train] torch.compile failed, using eager: {e}")

    # 5. Training Loop
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    log_file = os.path.join(os.path.dirname(weights_path), "training_metrics.csv")
    # The weights folder is otherwise created only when the weights are saved,
    # after this loop: on a fresh run the first open() below failed.
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    file_exists = os.path.exists(log_file)

    print(f"[Train] Starting training for {epochs} epochs on {len(dataset)} samples"
          + (f", the value on {VALUE_FRACTION:.3f} of them" if VALUE_FRACTION < 1.0 else "")
          + (f", value target {1 - VALUE_Q_WEIGHT:.2f} result + {VALUE_Q_WEIGHT:.2f} search value."
             if VALUE_Q_WEIGHT > 0 else ".")
          + (f" Promotion head on, PP weight {PROMO_WEIGHT:g}"
             f"{'' if dataset.has_pp else ' (no PP in the window: not trained)'}." if UNDERPROMOTION else ""))
    with open(log_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            # promo_loss (part of policy_loss) only with the promotion head
            writer.writerow(["cycle", "epoch", "lr", "total_loss", "policy_loss", "value_loss", "avg_grad_norm"]
                            + (["promo_loss"] if UNDERPROMOTION else []))

        for epoch in range(epochs):
            loss, pol_loss, val_loss, grad_norm, promo = train_one_epoch(
                net, loader, opt, device=device, grad_clip=1.0, ema_model=ema_model,
                sharpen_alpha=1.0, scaler=scaler
            )
            current_lr = opt.param_groups[0]['lr']
            print(f"Cycle {current_cycle} | Epoch {epoch+1:02d} | loss={loss:.4f} | pol_loss={pol_loss:.4f} | val_loss={val_loss:.4f} | grad_norm={grad_norm:.2f} | lr={current_lr:.6f}"
                  + (f" | promo_loss={promo:.4f}" if UNDERPROMOTION else ""))
            writer.writerow([current_cycle, epoch+1, f"{current_lr:.6e}", f"{loss:.6f}", f"{pol_loss:.6f}", f"{val_loss:.6f}", f"{grad_norm:.4f}"]
                            + ([f"{promo:.6f}"] if UNDERPROMOTION else []))
            f.flush()
            scheduler.step()

    # 6. Atomic saves
    weights_dir = os.path.dirname(weights_path)
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)
    import torch as _torch

    # Unwrap torch.compile wrapper so state_dict() returns plain keys (no _orig_mod. prefix)
    inner_net = net._orig_mod if hasattr(net, '_orig_mod') else net

    # EMA model (exponential moving average of the weights). ema_model.module
    # holds the averaged parameters and BatchNorm buffers copied from the raw
    # model (AveragedModel's use_buffers=False), which belong to the raw
    # weights.
    ema_net = ema_model.module if hasattr(ema_model, 'module') else ema_model

    # The network that plays gets BatchNorm statistics measured for its own
    # weights on a uniform sample of the replay window. play_net is ema_net
    # unless PLAZ_EXPORT_WEIGHTS=raw.
    play_net = copy.deepcopy(inner_net) if EXPORT_WEIGHTS == "raw" else ema_net
    n_bn = recalibrate_bn(play_net, dataset, device)
    print(f"[Train] Exported weights: {EXPORT_WEIGHTS}; BatchNorm statistics recomputed on {n_bn} positions")
    play_net.eval()
    ema_dict = ema_net.state_dict()
    play_dict = play_net.state_dict()

    _torch.save({
        'cycle': current_cycle,
        'model_state_dict': inner_net.state_dict(),  # RAW weights: needed to resume training
        'optimizer_state_dict': opt.state_dict(),
        'ema_state_dict': ema_dict,
    }, checkpoint_path + ".tmp")
    os.replace(checkpoint_path + ".tmp", checkpoint_path)

    # weights_path is loaded by the central server and arena workers as a plain model,
    # so save play_dict directly (already has clean keys, no _orig_mod. prefix).
    #
    # ATOMIC saves (tmp + os.replace): a blackout DURING the save doesn't
    # leave a truncated file. The full checkpoint above is already atomic;
    # this extends the same guarantee to .ema / weights_path / _jit.pt —
    # without it, a power loss while writing _jit.pt would leave a corrupted
    # file that the next cycle's EXPLORE couldn't load (a hard interruption
    # of the automated run).
    def _atomic_save(obj, path, is_jit=False):
        tmp = path + ".tmp"
        if is_jit:
            obj.save(tmp)
        else:
            _torch.save(obj, tmp)
        _fsync_path(tmp)  # the data before the name (see _fsync_path)
        os.replace(tmp, path)
        _fsync_path(os.path.dirname(os.path.abspath(path)))

    _atomic_save(ema_dict, weights_path + ".ema")
    _atomic_save(play_dict, weights_path)

    # play_net is traced: _jit.pt and weights_path hold the same weights (EMA
    # unless PLAZ_EXPORT_WEIGHTS=raw).
    with _torch.no_grad():
        # The tracing input has the network's in_planes.
        dummy_input = _torch.randn(1, in_planes, 8, 8, device=device)
        traced_model = _torch.jit.trace(play_net, dummy_input)
        _atomic_save(traced_model, weights_path.replace(".pt", "_jit.pt"), is_jit=True)

    print(f"[Train] Saved weights and full checkpoint -> {checkpoint_path}")
    return True

class ChunkedRandomSampler(Sampler):
    def __init__(self, data_source, chunk_size=100000):
        self.data_source = data_source
        self.chunk_size = chunk_size

    def __iter__(self):
        n = len(self.data_source)
        # 1. Build sequential indices grouped into chunks
        chunks = [list(range(i, min(i + self.chunk_size, n))) for i in range(0, n, self.chunk_size)]

        # 2. Shuffle the order of the chunks
        np.random.shuffle(chunks)

        for chunk in chunks:
            # 3. Shuffle within the chunk (physically contiguous on disk)
            np.random.shuffle(chunk)
            for idx in chunk:
                yield idx

    def __len__(self):
        return len(self.data_source)
