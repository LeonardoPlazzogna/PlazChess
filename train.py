import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
import os
import glob
import shutil
import csv

from model import PolicyValueNet

# Contempt (draw aversion) inserted into the deployed model's WDL value
# (value = P(win) - P(loss) - CONTEMPT*P(draw)). 0.0 = neutral; ~0.10 restores
# the draw aversion that used to be in Z (draw_penalty ~0.12) and is lost when
# switching to WDL. Doesn't affect training (the scalar value doesn't enter the
# loss), only the value used by the MCTS at inference. Tunable; changing it
# only requires a new training cycle (which re-traces the model), no C++ changes.
CONTEMPT = 0.10

def _strip_compiled_prefix(sd: dict) -> dict:
    """Strip _orig_mod. prefix added by torch.compile's state_dict()."""
    if sd and any(k.startswith("_orig_mod.") for k in sd):
        return {k[len("_orig_mod."):]: v for k, v in sd.items()}
    return sd

def _peek_npz_planes(npz_path: str, key: str = "X") -> int:
    """Reads ONLY the header of key.npy inside the .npz to get the number
    of planes (X.shape[1]) without loading the whole array. Falls back to a
    full load."""
    import zipfile
    try:
        with zipfile.ZipFile(npz_path) as z:
            with z.open(f"{key}.npy") as f:
                ver = np.lib.format.read_magic(f)
                shape, _fortran, _dtype = np.lib.format._read_array_header(f, ver)
        return int(shape[1])
    except Exception:
        with np.load(npz_path) as d:
            return int(d[key].shape[1])

def build_disk_replay_buffer(npz_paths: list, out_dir: str, cycle: int) -> str:
    """
    Builds a merged Replay Buffer on disk without loading everything into RAM.
    (Silenced version so as not to pollute the self-play logs)
    """
    old_mmaps = glob.glob(os.path.join(out_dir, "mmap_replay_buffer_c*_*.npy"))
    for old_file in old_mmaps:
        try:
            file_cycle = int(os.path.basename(old_file).split("_c")[1].split("_")[0])
            if file_cycle < cycle:
                os.remove(old_file)
        except Exception:
            pass

    total_samples = 0
    n_planes = None  # inferred from the data (X.shape[1]), no longer a fixed 18
    for p in npz_paths:
        if os.path.exists(p):
            with np.load(p) as d:
                total_samples += d["X"].shape[0]
                if n_planes is None:
                    n_planes = int(d["X"].shape[1])

    if total_samples == 0:
        raise RuntimeError("No data found in provided .npz files.")

    prefix = os.path.join(out_dir, f"mmap_replay_buffer_c{cycle}")

    if os.path.exists(f"{prefix}_X.npy"):
        return prefix

    x_path = f"{prefix}_X.npy"
    pf_path = f"{prefix}_PF.npy"
    pd_path = f"{prefix}_PD.npy"
    z_path = f"{prefix}_Z.npy"
    m_path = f"{prefix}_M.npy"   # moves-left target

    X_fp = np.lib.format.open_memmap(x_path, mode='w+', dtype=np.float32, shape=(total_samples, n_planes, 8, 8))
    PF_fp = np.lib.format.open_memmap(pf_path, mode='w+', dtype=np.float32, shape=(total_samples, 64))
    PD_fp = np.lib.format.open_memmap(pd_path, mode='w+', dtype=np.float16, shape=(total_samples, 64, 64))
    Z_fp = np.lib.format.open_memmap(z_path, mode='w+', dtype=np.float32, shape=(total_samples,))
    M_fp = np.lib.format.open_memmap(m_path, mode='w+', dtype=np.float32, shape=(total_samples,))

    idx = 0
    for p in npz_paths:
        if not os.path.exists(p): continue
        try:
            with np.load(p) as d:
                n = d["X"].shape[0]
                X_fp[idx:idx+n] = d["X"]
                PF_fp[idx:idx+n] = d["PF"]
                PD_fp[idx:idx+n] = d["PD"].astype(np.float16)
                z = d["Z"]
                if z.ndim == 2 and z.shape[1] == 1:
                    z = z[:, 0]
                Z_fp[idx:idx+n] = z
                # moves-left target. Zero-padded if an old dataset doesn't
                # contain it (the MLH loss will be effectively zeroed out on
                # those samples, see train_one_epoch).
                M_fp[idx:idx+n] = d["M"] if "M" in d.files else 0.0
                idx += n
        except Exception:
            pass # Silently ignore errors so as not to break the loop

    X_fp.flush(); PF_fp.flush(); PD_fp.flush(); Z_fp.flush(); M_fp.flush()
    del X_fp, PF_fp, PD_fp, Z_fp, M_fp
    return prefix

# ----------------------------
# Dataset (Memory Optimized)
# ----------------------------
class ChessDataset(Dataset):
    """
    Memory-safe loader. Reads data directly from SSD row by row, bypassing
    system RAM.
    """
    def __init__(self, buffer_prefix: str):
        self.X = np.load(f"{buffer_prefix}_X.npy", mmap_mode='r')
        self.PF = np.load(f"{buffer_prefix}_PF.npy", mmap_mode='r')
        self.PD = np.load(f"{buffer_prefix}_PD.npy", mmap_mode='r')
        self.Z = np.load(f"{buffer_prefix}_Z.npy", mmap_mode='r')
        self.M = np.load(f"{buffer_prefix}_M.npy", mmap_mode='r')  # moves-left target
        self.n_planes = int(self.X.shape[1])  # number of input planes

        self.length = self.X.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # np.array(...) forces NumPy to PHYSICALLY load only this specific row from disk
        return (
            torch.from_numpy(np.array(self.X[idx])).float(),
            torch.from_numpy(np.array(self.PF[idx])).float(),
            torch.from_numpy(np.array(self.PD[idx])).float(), # Convert float16 to float32 here
            torch.tensor(self.Z[idx], dtype=torch.float32),
            torch.tensor(self.M[idx], dtype=torch.float32),
        )

@torch.no_grad()
def _sharpen_probs(p: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha is None or abs(alpha - 1.0) < 1e-8:
        return p
    q = torch.clamp(p, min=1e-12) ** alpha
    q = q / (q.sum(dim=-1, keepdim=True) + 1e-12)
    return q

def train_one_epoch(net: nn.Module, loader: DataLoader, optimizer: optim.Optimizer,
                    device: str = "cpu", grad_clip: float = 1.0,
                    ema_model: AveragedModel | None = None, sharpen_alpha: float = 1.0,
                    scaler=None) -> tuple:
    net.train()
    total_loss = 0.0
    total_pol_loss = 0.0
    total_val_loss = 0.0
    total_grad_norm = 0.0
    batches = 0
    huber = nn.SmoothL1Loss(reduction="mean")
    use_amp = scaler is not None and device != "cpu"

    for X, PF, PD, Z, M in loader:
        X, PF, PD, Z, M = (X.to(device, non_blocking=True), PF.to(device, non_blocking=True),
                           PD.to(device, non_blocking=True), Z.to(device, non_blocking=True),
                           M.to(device, non_blocking=True))

        with torch.cuda.amp.autocast(enabled=use_amp):
            # extended forward -> (from, delta, scalar_value, wdl_logits, moves_left).
            from_logits, delta_logits, v, wdl_logits, moves_left = net(X, return_aux=True)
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

            loss_policy = (loss_from + loss_delta).mean()

            # --- Value as WDL (cross-entropy) instead of scalar regression ---
            # WDL target derived from Z (relative to the side to move): Z=+1 win
            # (class 0), Z=-1 loss (class 2), otherwise draw (class 1; for a
            # draw Z = -draw_penalty, |Z| < 0.5).
            wdl_target = torch.ones_like(Z, dtype=torch.long)  # default: draw (1)
            wdl_target[Z > 0.5] = 0   # win
            wdl_target[Z < -0.5] = 2  # loss
            loss_value = F.cross_entropy(wdl_logits, wdl_target)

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
        total_grad_norm += grad_norm
        batches += 1

    n = len(loader.dataset)
    # Return a tuple with all the metrics
    return (total_loss / n, total_pol_loss / n, total_val_loss / n, total_grad_norm / max(1, batches))

def run_training_cycle(data_files: list, weights_path: str, epochs: int, batch_size: int, base_lr: float, device: str, current_cycle: int) -> bool:
    if not data_files:
        print("[Train] No dataset found.")
        return False

    data_files.sort()
    print(f"[Train] Using device: {device} for Cycle {current_cycle}")

    import torch
    torch.backends.cudnn.benchmark = True   # picks the optimal cuDNN kernel for a fixed shape
    torch.set_float32_matmul_precision("high")  # TF32 on recent GPUs

    # Number of input planes inferred from the data (no longer a fixed 18),
    # so the network matches the representation produced by the C++ encoder.
    in_planes = _peek_npz_planes(data_files[0])
    net = PolicyValueNet(in_planes=in_planes, contempt=CONTEMPT).to(device)

    # 1. Load historical weights (if they exist)
    checkpoint_path = weights_path.replace(".pt", "_checkpoint.pt")
    if os.path.exists(checkpoint_path):
        try:
            print(f"[Train] Resuming full checkpoint from {checkpoint_path}...")
            ckpt = torch.load(checkpoint_path, map_location=device)
            sd = _strip_compiled_prefix(ckpt.get('model_state_dict', ckpt))
            net.load_state_dict(sd)
        except Exception as e:
            print(f"[Warn] Could not load checkpoint: {e}")
    elif os.path.exists(weights_path):
        try:
            print(f"[Train] Loading previous raw weights from {weights_path}...")
            sd = _strip_compiled_prefix(torch.load(weights_path, map_location=device))
            net.load_state_dict(sd, strict=False)
        except Exception as e:
            print(f"[Warn] Could not load weights: {e}")

    # 2. Optimizer and EMA
    opt = optim.AdamW(net.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=1e-4)
    ema_decay = 0.999
    ema_model = AveragedModel(net._orig_mod if hasattr(net, '_orig_mod') else net,
                            avg_fn=lambda avg, p, n: avg * ema_decay + p * (1.0 - ema_decay))

    # Restore optimizer and EMA state if present
    if os.path.exists(checkpoint_path):
        try:
            if 'optimizer_state_dict' in ckpt:
                opt.load_state_dict(ckpt['optimizer_state_dict'])
                # Force the new cycle's LR (the optimizer state had the old LR)
                for param_group in opt.param_groups:
                    param_group['lr'] = base_lr
                    if 'initial_lr' in param_group:
                        param_group['initial_lr'] = base_lr
            print(f"[Train] Restored AdamW state with new LR={base_lr:.2e}")
            if 'ema_state_dict' in ckpt:
                ema_model_dict = ema_model.module.state_dict() if hasattr(ema_model, 'module') else ema_model.state_dict()
                for k, v in ckpt['ema_state_dict'].items():
                    if k in ema_model_dict: ema_model_dict[k].copy_(v)
        except Exception as e: pass

    # 3. Disk mapping and Dataloader
    out_dir = os.path.dirname(data_files[0]) if data_files else "."
    prefix = build_disk_replay_buffer(data_files, out_dir, current_cycle)

    dataset = ChessDataset(prefix)
    sampler = ChunkedRandomSampler(dataset, chunk_size=100000)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,               # Use our chunked sampler
        # shuffle=True,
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

    if device != "cpu" and hasattr(torch, "compile") and os.name != "nt":  # Windows: eager (inductor/Triton fails lazily, outside the try/except)
        try:
            net = torch.compile(net, mode="max-autotune", fullgraph=False)
            print("[Train] torch.compile enabled (max-autotune)")
        except Exception as e:
            print(f"[Train] torch.compile failed, using eager: {e}")

    # 5. Training Loop
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    log_file = os.path.join(os.path.dirname(weights_path), "training_metrics.csv")
    file_exists = os.path.exists(log_file)

    print(f"[Train] Starting training for {epochs} epochs on {len(dataset)} samples.")
    with open(log_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["cycle", "epoch", "lr", "total_loss", "policy_loss", "value_loss", "avg_grad_norm"])

        for epoch in range(epochs):
            loss, pol_loss, val_loss, grad_norm = train_one_epoch(
                net, loader, opt, device=device, grad_clip=1.0, ema_model=ema_model,
                sharpen_alpha=1.0, scaler=scaler
            )
            current_lr = opt.param_groups[0]['lr']
            print(f"Cycle {current_cycle} | Epoch {epoch+1:02d} | loss={loss:.4f} | pol_loss={pol_loss:.4f} | val_loss={val_loss:.4f} | grad_norm={grad_norm:.2f} | lr={current_lr:.6f}")
            writer.writerow([current_cycle, epoch+1, f"{current_lr:.6e}", f"{loss:.6f}", f"{pol_loss:.6f}", f"{val_loss:.6f}", f"{grad_norm:.4f}"])
            f.flush()
            scheduler.step()

    # 6. Atomic saves
    weights_dir = os.path.dirname(weights_path)
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)
    import torch as _torch

    # Unwrap torch.compile wrapper so state_dict() returns plain keys (no _orig_mod. prefix)
    inner_net = net._orig_mod if hasattr(net, '_orig_mod') else net

    # EMA model (exponential moving average of the weights): this is the
    # "smoothed"/more stable version used for play. ema_model.module is a
    # full nn.Module that CONTAINS the EMA weights (averaged parameters) +
    # the BatchNorm buffers already synced from the source model
    # (use_buffers=False is AveragedModel's default, which copies the
    # running_mean/var from the raw model on every update instead of
    # averaging them). ema_dict is its state_dict.
    ema_net = ema_model.module if hasattr(ema_model, 'module') else ema_model
    ema_dict = ema_net.state_dict()

    _torch.save({
        'cycle': current_cycle,
        'model_state_dict': inner_net.state_dict(),  # RAW weights: needed to resume training
        'optimizer_state_dict': opt.state_dict(),
        'ema_state_dict': ema_dict,
    }, checkpoint_path + ".tmp")
    os.replace(checkpoint_path + ".tmp", checkpoint_path)

    # weights_path is loaded by the central server and arena workers as a plain model,
    # so save ema_dict directly (already has clean keys, no _orig_mod. prefix).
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
        os.replace(tmp, path)

    _atomic_save(ema_dict, weights_path + ".ema")
    _atomic_save(ema_dict, weights_path)

    # FIXED BUG: previously inner_net was traced (RAW/instantaneous weights),
    # while weights_path — the file loaded by the Python side — contains the
    # EMA weights. So the JIT model (_jit.pt) loaded by LibTorch/C++ for
    # self-play/arena ran on a DIFFERENT weight set (raw, noisier) than
    # intended. Now ema_net is traced, consistent with the ema_dict saved
    # above: _jit.pt and weights_path derive from the SAME identical weight
    # set (EMA).
    ema_net.eval()
    with _torch.no_grad():
        # FIXED BUG: the tracing dummy used to be randn(1, 18, 8, 8)
        # HARDCODED, but with the history features the model is built with
        # in_planes=105 (see _peek_npz_planes above). An 18-channel input
        # makes jit.trace fail
        # (conv1 expects in_planes channels) AFTER the epoch has already been
        # trained -> lost cycle and interrupted run. Now it uses the SAME
        # in_planes the model was built with, so tracing is correct for any
        # feature layout (18 or 105).
        dummy_input = _torch.randn(1, in_planes, 8, 8, device=device)
        traced_model = _torch.jit.trace(ema_net, dummy_input)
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

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Train] Using device: {device}")

    # Number of planes from the data (legacy standalone path, not used by the conductor).
    _dfs = sorted(glob.glob("./saved_games_pgn/data/*.npz"))
    _in_planes = _peek_npz_planes(_dfs[0]) if _dfs else 18
    net = PolicyValueNet(in_planes=_in_planes, contempt=CONTEMPT).to(device)

    # SAFE LOAD: Load previous weights if they exist to continue training
    WEIGHTS_PATH = "policy_value_net.pt"
    if os.path.exists(WEIGHTS_PATH):
        try:
            print(f"[Train] Loading previous weights from {WEIGHTS_PATH}...")
            state_dict = torch.load(WEIGHTS_PATH, map_location=device)
            net.load_state_dict(state_dict)
        except Exception as e:
            print(f"[Warn] Could not load previous weights: {e}")

    # Optimizer
    base_lr = 1e-3
    opt = optim.AdamW(net.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=1e-4)

    # EMA
    ema_decay = 0.999
    ema_model = AveragedModel(net, avg_fn=lambda avg, p, n: avg * ema_decay + p * (1.0 - ema_decay))

    data_files = glob.glob("./saved_games_pgn/data/*.npz")
    if not data_files:
        print("[Train] No dataset found.")
        exit()

    # Sort files to ensure deterministic order if needed
    data_files.sort()

    out_dir = "./saved_games_pgn/data/"
    prefix = build_disk_replay_buffer(data_files, out_dir, cycle=0)

    dataset = ChessDataset(prefix)
    sampler = ChunkedRandomSampler(dataset, chunk_size=100000)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,               # Use our chunked sampler
        # shuffle=True,
        num_workers=4,
        pin_memory=(device == "cuda"),
        persistent_workers=True
    )

    epochs = 10
    warmup_epochs = 2
    t_max = max(1, epochs - warmup_epochs)

    scheduler_warmup = optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warmup_epochs)
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(epochs - warmup_epochs))
    scheduler = optim.lr_scheduler.SequentialLR(
        opt, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs]
    )

    print(f"[Train] Starting training for {epochs} epochs on {len(dataset)} samples.")

    # --- CSV LOG FILE SETUP ---
    log_file = "training_metrics.csv"
    file_exists = os.path.exists(log_file)

    with open(log_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["epoch", "lr", "total_loss", "policy_loss", "value_loss", "avg_grad_norm"])

        for epoch in range(epochs):
            # unpack the returned metrics
            loss, pol_loss, val_loss, grad_norm = train_one_epoch(
                net, loader, opt, device=device, grad_clip=1.0, ema_model=ema_model, sharpen_alpha=1.0
            )
            current_lr = opt.param_groups[0]['lr']

            print(f"Epoch {epoch+1:02d} | loss={loss:.4f} | pol_loss={pol_loss:.4f} | val_loss={val_loss:.4f} | grad_norm={grad_norm:.2f} | lr={current_lr:.6f}")

            # Write to file
            writer.writerow([epoch+1, f"{current_lr:.6e}", f"{loss:.6f}", f"{pol_loss:.6f}", f"{val_loss:.6f}", f"{grad_norm:.4f}"])
            f.flush() # Force the write to disk so no data is lost on interruption

            scheduler.step()

    # SAFE SAVE: Atomic write
    tmp_path = WEIGHTS_PATH + ".tmp"
    torch.save(ema_model.module.state_dict(), tmp_path)
    os.replace(tmp_path, WEIGHTS_PATH) # Atomic replace prevents corruption

    # Backup raw weights too
    torch.save(net.state_dict(), "policy_value_net_raw.pt")

    print("[Train] Saved model successfully.")
