"""Per-cycle check of the value head (conductor, VALUE_CHECK): does it judge
positions or remember games? The current candidate (trained up to the
previous cycle) is evaluated on positions of the cycle just played, which it
has never seen, and on positions of its own training window; a
one-parameter material count, tanh(k * material) fitted on the same
positions, is the reference.
"""
import glob
import os

import numpy as np
import torch

PIECE_VALUES = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)  # P N B R Q K: own planes 0-5, opponent 6-11


def material(X: np.ndarray) -> np.ndarray:
    own = (X[:, 0:6].sum(axis=(2, 3)) * PIECE_VALUES).sum(axis=1)
    opp = (X[:, 6:12].sum(axis=(2, 3)) * PIECE_VALUES).sum(axis=1)
    return own - opp


def material_mse(X: np.ndarray, Z: np.ndarray) -> float:
    mat = material(X)
    return float(min(np.mean((np.tanh(k * mat) - Z) ** 2) for k in np.linspace(0.05, 1.5, 59)))


def net_values(net, X: np.ndarray, device: str, bs: int = 2048) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            v = net(torch.from_numpy(np.ascontiguousarray(X[i:i + bs], dtype=np.float32)).to(device))[2]
            out.append(v.float().reshape(-1).cpu().numpy())
    return np.concatenate(out)


def new_positions(cycle_dir: str, max_rows: int, seed: int) -> tuple:
    """Up to max_rows positions of a cycle's data files, files drawn at random."""
    files = sorted(glob.glob(os.path.join(cycle_dir, "*.npz")))
    rng = np.random.default_rng(seed)
    X, Z, n = [], [], 0
    for i in rng.permutation(len(files)):
        try:
            with np.load(files[i]) as d:
                X.append(d["X"]); Z.append(d["Z"].reshape(-1))
        except Exception:
            continue
        n += len(Z[-1])
        if n >= max_rows:
            break
    X, Z = np.concatenate(X), np.concatenate(Z)
    keep = np.sort(rng.choice(len(Z), size=min(max_rows, len(Z)), replace=False))
    return X[keep], Z[keep]


def seen_positions(prefixes: list, max_rows: int, seed: int) -> tuple:
    """Up to max_rows positions drawn from training caches."""
    import train
    ds = train.ChessDataset(prefixes)
    rows = np.sort(np.random.default_rng(seed).choice(len(ds), size=min(max_rows, len(ds)), replace=False))
    Z = np.concatenate([np.asarray(q["Z"]) for q in ds.parts])[rows]
    return ds.inputs(rows), Z


def check(net_path: str, new_dir: str, seen_prefixes: list, device: str = None,
          max_rows: int = 20000, seed: int = 0) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Xn, Zn = new_positions(new_dir, max_rows, seed)
    Xs, Zs = seen_positions(seen_prefixes, max_rows, seed)
    net = torch.jit.load(net_path, map_location=device).eval()
    try:
        vn, vs = net_values(net, Xn, device), net_values(net, Xs, device)
    finally:
        del net
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return dict(mse_new=round(float(np.mean((vn - Zn) ** 2)), 4), mse_seen=round(float(np.mean((vs - Zs) ** 2)), 4),
                material_new=round(material_mse(Xn, Zn), 4), material_seen=round(material_mse(Xs, Zs), 4),
                rows_new=int(len(Zn)), rows_seen=int(len(Zs)))
