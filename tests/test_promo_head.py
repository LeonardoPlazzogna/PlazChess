"""The promotion head in training (PLAZ_UNDERPROMOTION).

  1. Model: with the head the rest of the network is the same as without it
     (same weights from the same seed, same outputs); the outputs gain the
     head at the end, [B,8,3,4] in the engine's layout (file, direction,
     piece) read off the 7th rank, and it starts at the heuristic's shares
     (93% to the queen).
  2. Loss: the from, to and piece cross-entropies add up to the
     cross-entropy of the whole move distribution, worked out move by move
     for random distributions with promotions. One training run per case on
     the CPU from the same seed, each in its own process and data copy: with
     the head, on data without PP, the losses and the weights are those
     without it (the head is not trained); on data with PP the promotion
     loss is positive.
  3. A small network learns the piece of the target: the knight when every
     PP row says knight, the queen when every row says queen.
  4. Export: run_training_cycle with the head exports 4 outputs and logs
     promo_loss; without it, 3 outputs and no promo_loss column. A
     checkpoint with the head and a network without it, or the other way
     round, stops the training (check_same_head).
  5. Parity: the engine reads the exported network as PyTorch does
     (promo_parity on positions with promotions for both colors): the same
     raw outputs, and priors equal to those worked out here from PyTorch's
     outputs. A network without the head gives the queen the whole cell.

Data: explore games of the engine with --underpromotion and the material
evaluator.
usage: python tests/test_promo_head.py
"""
import csv
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from model import PolicyValueNet  # noqa: E402

BUILD = os.path.join(repo, "engine_cpp", "build")
ENV = dict(os.environ, OMP_NUM_THREADS="4")
for k in ("PLAZ_UNDERPROMOTION", "PLAZ_PROMO_WEIGHT", "PLAZ_BLOCKS"):
    ENV.pop(k, None)
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def sparse_inputs(n, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 105, 8, 8, generator=g) < 0.1).float()  # 0/1 like the real planes


def same_tensors(a, b, keys):
    return all(torch.equal(a[k], b[k]) for k in keys)


# $PLAZ_TMP for the temporary folder (large files), else the system's
tmp = tempfile.mkdtemp(prefix="promo_head_", dir=os.environ.get("PLAZ_TMP"))
try:
    # ---------------------------------------------------------------- data
    src = os.path.join(tmp, "src", "cycle_1")
    p = subprocess.run([os.path.join(BUILD, "selfplay_engine"), "--mode", "explore", "--cycle", "1", "--n-games", "24",
                        "--n-threads", "1", "--backend", "material", "--base-seed", "20261028", "--max-plies", "300",
                        "--underpromotion", "true", "--out-dir", src], capture_output=True, text=True, timeout=1800)
    files = sorted(glob.glob(os.path.join(src, "*.npz")))
    if p.returncode != 0 or not files:
        sys.exit(f"explore failed: {p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    nopp = os.path.join(tmp, "src_nopp", "cycle_1")
    os.makedirs(nopp)
    for f in files:
        with np.load(f) as d:
            np.savez(os.path.join(nopp, os.path.basename(f)), **{k: d[k] for k in d.files if k != "PP"})

    def data_copy(source, name):
        dst = os.path.join(tmp, "runs", name, "cycle_1")
        shutil.copytree(source, dst)
        return dst

    # ---------------------------------------------------------------- 1. model
    torch.manual_seed(0)
    plain = PolicyValueNet(in_planes=105, channels=32, n_blocks=2)
    torch.manual_seed(0)
    head = PolicyValueNet(in_planes=105, channels=32, n_blocks=2, promo_head=True)
    plain.eval()
    head.eval()
    with torch.no_grad():
        start = torch.softmax(head(sparse_inputs(4, 3))[3], dim=3)
    shares = torch.tensor([1.0, 0.02, 0.01, 0.05]) / 1.08  # queen, rook, bishop, knight
    check("model: the head starts at the heuristic's shares (queen 93%) in every position",
          torch.allclose(start, shares.expand_as(start), atol=1e-6),
          "first position, file a, straight: " + " ".join(f"{v:.4f}" for v in start[0, 0, 1].tolist()))
    # random last-layer weights, so that the layout check below sees every file, direction and piece
    torch.nn.init.normal_(head.promo_head[-1].weight, std=0.5)
    x = sparse_inputs(6, 1)
    with torch.no_grad():
        o_plain, o_head = plain(x), head(x)
        a_plain, a_head = plain(x, return_aux=True), head(x, return_aux=True)
        rank7 = head.promo_head(head.trunk(head.stem(x))[:, :, 6:7, :])  # [B, 12, 1, 8]
    sp, sh = plain.state_dict(), head.state_dict()
    extra = sorted(set(sh) - set(sp))
    check("model: with the head, the rest of the network is the same",
          set(sp) <= set(sh) and same_tensors(sp, sh, sp) and extra and all(k.startswith("promo_head.") for k in extra),
          f"{len(extra)} more tensors, all promo_head.*")
    layout_ok = all(torch.equal(o_head[3][:, f, d, k], rank7[:, d * 4 + k, 0, f])
                    for f in range(8) for d in range(3) for k in range(4))
    check("model: outputs gain the head at the end, [B,8,3,4] = (file, direction, piece) of the 7th rank",
          len(o_plain) == 3 and len(o_head) == 4 and len(a_plain) == 5 and len(a_head) == 6
          and all(torch.equal(u, v) for u, v in zip(o_plain, o_head[:3]))
          and all(torch.equal(u, v) for u, v in zip(a_plain, a_head[:5]))
          and tuple(o_head[3].shape) == (6, 8, 3, 4) and torch.equal(o_head[3], a_head[5]) and layout_ok)

    # ---------------------------------------------------------------- cache
    import train  # noqa: E402
    c_pp, c_old = data_copy(src, "cache_pp"), data_copy(nopp, "cache_nopp")
    f_pp, f_old = sorted(glob.glob(os.path.join(c_pp, "*.npz"))), sorted(glob.glob(os.path.join(c_old, "*.npz")))
    want_pp = np.concatenate([np.load(f)["PP"] for f in f_pp])
    ds = train.ChessDataset(train.build_disk_replay_buffer(f_pp + f_old))
    n_pp = len(want_pp)
    promo_rows = np.flatnonzero(want_pp.reshape(n_pp, -1).any(axis=1))
    items_ok = len(ds[0]) == 8 and all(torch.equal(ds[int(i)][7], torch.from_numpy(want_pp[i]))
                                       for i in list(promo_rows) + [0, n_pp - 1])
    check("cache: PP as in the files; a cycle without PP gets zero rows",
          ds.has_pp and np.array_equal(np.asarray(ds.parts[0]["PP"]), want_pp) and ds.parts[1]["PP"] is None
          and len(promo_rows) > 0 and items_ok and torch.equal(ds[n_pp + 3][7], torch.zeros(8, 3, 4)),
          f"{n_pp} rows with PP ({len(promo_rows)} with a promotion, each item checked), {len(ds) - n_pp} without")
    pp_cache = os.path.join(c_pp, train.CACHE_NAME + "_PP.npy")
    if os.path.exists(pp_cache):
        os.remove(pp_cache)  # as a cache built before PP existed
    again = train.ChessDataset(train.build_disk_replay_buffer(f_pp))
    check("cache: a cache without PP for data with PP is rebuilt",
          os.path.exists(pp_cache) and np.array_equal(np.asarray(again.parts[0]["PP"]), want_pp))
    del ds, again

    # ---------------------------------------------------------------- 2. loss
    # from + to|from + promo_loss = the cross-entropy of the whole move
    # distribution, a promotion's four pieces being four moves: a random
    # distribution over ordinary moves and promotions (canonical frame,
    # rank 7 -> rank 8), worked out move by move
    g = np.random.default_rng(5)
    B = 4
    from_l, delta_l, promo_l = (torch.from_numpy(g.normal(size=s).astype(np.float32))
                                for s in ((B, 64), (B, 64, 64), (B, 8, 3, 4)))
    PFt, PDt, PPt, joint = np.zeros((B, 64)), np.zeros((B, 64, 64)), np.zeros((B, 8, 3, 4)), np.zeros(B)
    lf, ld, lp = (torch.log_softmax(from_l, 1).double().numpy(), torch.log_softmax(delta_l, 2).double().numpy(),
                  torch.log_softmax(promo_l, 3).double().numpy())
    for b in range(B):
        moves = [("o", int(g.integers(0, 48)), int(g.integers(0, 64))) for _ in range(6)]
        moves += [("p", fl, d, k) for fl, d in ((0, 1), (0, 2), (3, 0), (3, 1), (7, 0)) for k in range(4)]
        p = g.dirichlet(np.ones(len(moves)))
        for m, w in zip(moves, p):
            if m[0] == "o":
                f, t = m[1], m[2]
                joint[b] -= w * (lf[b, f] + ld[b, f, t])
            else:
                f, t = 48 + m[1], 56 + m[1] + m[2] - 1
                PPt[b, m[1], m[2], m[3]] += w
                joint[b] -= w * (lf[b, f] + ld[b, f, t] + lp[b, m[1], m[2], m[3]])
            PFt[b, f] += w
            PDt[b, f, t] += w
        PDt[b] /= np.maximum(PFt[b][:, None], 1e-30)
        PPt[b] /= np.maximum(PPt[b].sum(axis=2, keepdims=True), 1e-30)
    PFt, PDt, PPt = (torch.from_numpy(a.astype(np.float32)) for a in (PFt, PDt, PPt))
    parts = (-(PFt * torch.log_softmax(from_l, 1)).sum(1)
             + (PFt * -(PDt * torch.log_softmax(delta_l, 2)).sum(2)).sum(1)
             + train.promo_loss(promo_l, PPt, PFt, PDt))
    check("loss: from + to + piece = the cross-entropy of the whole move distribution",
          np.allclose(parts.double().numpy(), joint, rtol=1e-5, atol=1e-5),
          f"largest difference {float(np.abs(parts.double().numpy() - joint).max()):.1e}")

    driver = os.path.join(tmp, "driver.py")
    with open(driver, "w") as f:
        f.write('''import glob, os, sys
import numpy as np, torch
code, data, out, with_head = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
sys.path.insert(0, code)
import train
ds = train.ChessDataset(train.build_disk_replay_buffer(sorted(glob.glob(os.path.join(data, "*.npz")))))
torch.manual_seed(0)
np.random.seed(0)
net = train.PolicyValueNet(in_planes=ds.n_planes, channels=32, n_blocks=2, contempt=0.0,
                           **({"promo_head": True} if with_head else {}))
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=1e-4)
loader = torch.utils.data.DataLoader(ds, batch_size=64, sampler=train.ChunkedRandomSampler(ds, 100000), num_workers=0)
res = [list(train.train_one_epoch(net, loader, opt, device="cpu", grad_clip=1.0)) for _ in range(2)]
torch.save({"losses": res, "state": net.state_dict(), "items": len(ds[0])}, out)
''')

    def train_run(source, name, with_head=False):
        out = os.path.join(tmp, f"{name}.pt")
        r = subprocess.run([sys.executable, driver, repo, data_copy(source, name), out, "1" if with_head else "0"],
                           capture_output=True, text=True, timeout=3600, env=ENV)
        if r.returncode != 0:
            print(r.stdout[-1500:], r.stderr[-3000:])
            return None
        return torch.load(out)

    plain_nopp = train_run(nopp, "plain_nopp")
    plain_pp = train_run(src, "plain_pp")
    head_nopp = train_run(nopp, "head_nopp", with_head=True)
    head_pp = train_run(src, "head_pp", with_head=True)
    runs_ok = all(r is not None for r in (plain_nopp, plain_pp, head_nopp, head_pp))
    check("loss: the training runs", runs_ok)
    if runs_ok:
        four = lambda r: [e[:4] for e in r["losses"]]  # noqa: E731
        check("loss: dataset items gain PP only with PP in the data",
              (plain_nopp["items"], plain_pp["items"]) == (7, 8))
        check("loss: with the head, data without PP: the losses and weights of no head",
              four(head_nopp) == four(plain_nopp) and same_tensors(head_nopp["state"], plain_nopp["state"], plain_nopp["state"])
              and all(e[4] == 0.0 for e in head_nopp["losses"]))
        promo = [e[4] for e in head_pp["losses"]]
        check("loss: with the head, data with PP: a positive promotion loss",
              all(v > 0 for v in promo),
              f"promotion loss by epoch {[round(v, 5) for v in promo]}")

    # ---------------------------------------------------------------- 3. learning

    def cell_mass(PF, PD):
        m = np.zeros((PF.shape[0], 8, 3), dtype=np.float32)
        for fl in range(8):
            for d in range(3):
                t = fl + d - 1
                if 0 <= t < 8:
                    m[:, fl, d] = PF[:, 48 + fl] * PD[:, 48 + fl, 56 + t]
        return m

    def learn(target):
        folder = data_copy(src, f"learn_{target}")
        for f in glob.glob(os.path.join(folder, "*.npz")):
            with np.load(f) as d:
                arrays = {k: d[k] for k in d.files}
            present = arrays["PP"].sum(axis=3, keepdims=True) > 0
            one_hot = np.array([0, 0, 0, 1] if target == "knight" else [1, 0, 0, 0], dtype=np.float32)
            arrays["PP"] = np.where(present, one_hot, 0).astype(np.float32)
            np.savez(f, **arrays)
        ds = train.ChessDataset(train.build_disk_replay_buffer(sorted(glob.glob(os.path.join(folder, "*.npz")))))
        if ds.parts[0]["PP"] is None:
            return 0.0, 0.0, 0  # no PP in the cache: fails below
        PF, PD, PP = ds.column("PF"), ds.column("PD").astype(np.float32), np.asarray(ds.parts[0]["PP"])
        rows = (cell_mass(PF, PD) > 0.01) & (PP.sum(axis=3) > 0)
        X = torch.from_numpy(ds.column("X"))
        torch.manual_seed(0)
        np.random.seed(0)
        net = PolicyValueNet(in_planes=ds.n_planes, channels=64, n_blocks=2, promo_head=True)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=1e-4)
        loader = torch.utils.data.DataLoader(ds, batch_size=128, sampler=train.ChunkedRandomSampler(ds, 100000),
                                             num_workers=0)

        def p_piece(k):
            net.eval()
            with torch.no_grad():
                p = torch.softmax(net(X)[3], dim=3)[..., k].numpy()
            net.train()
            return float(p[rows].mean())

        k = 3 if target == "knight" else 0
        before = p_piece(k)
        for _ in range(15):
            train.train_one_epoch(net, loader, opt, device="cpu", grad_clip=1.0)
        return before, p_piece(k), int(rows.sum())

    kb, ka, kn = learn("knight")
    qb, qa, qn = learn("queen")
    check("learning: the knight when the target is the knight", ka > 0.9 and ka > kb,
          f"P(knight) on {kn} promotion rows {kb:.2f} -> {ka:.2f}")
    check("learning: the queen when the target is the queen", qa > 0.9 and qa > qb,
          f"P(queen) on {qn} promotion rows {qb:.2f} -> {qa:.2f}")

    # ---------------------------------------------------------------- 4. export
    exp_driver = os.path.join(tmp, "export.py")
    with open(exp_driver, "w") as f:
        f.write('''import glob, os, sys
code, data, weights = sys.argv[1:4]
sys.path.insert(0, code)
import train
ok = train.run_training_cycle(sorted(glob.glob(os.path.join(data, "*.npz"))), weights, 1, batch_size=256,
                              base_lr=1e-3, device="cpu", current_cycle=1)
sys.exit(0 if ok else 3)
''')

    def export(name, with_head, data=None, weights_dir=None):
        weights = os.path.join(weights_dir or os.path.join(tmp, f"w_{name}"), "policy_value_net.pt")
        env = dict(ENV, PLAZ_BLOCKS="1")
        if with_head:
            env["PLAZ_UNDERPROMOTION"] = "1"
        r = subprocess.run([sys.executable, exp_driver, repo, data or data_copy(src, f"exp_{name}"), weights],
                           capture_output=True, text=True, timeout=3600, env=env)
        return r, weights

    r_head, w_head = export("head", True)
    r_plain, w_plain = export("plain", False)
    exported = r_head.returncode == 0 and r_plain.returncode == 0
    if not exported:
        print(r_head.stdout[-1500:], r_head.stderr[-3000:], r_plain.stdout[-1500:], r_plain.stderr[-3000:])
    check("export: run_training_cycle with and without the head", exported)
    if exported:
        jit_head = torch.jit.load(w_head.replace(".pt", "_jit.pt"))
        jit_plain = torch.jit.load(w_plain.replace(".pt", "_jit.pt"))
        with torch.no_grad():
            oh, op = jit_head(sparse_inputs(2, 2)), jit_plain(sparse_inputs(2, 2))
        rows_head = list(csv.reader(open(os.path.join(os.path.dirname(w_head), "training_metrics.csv"))))
        rows_plain = list(csv.reader(open(os.path.join(os.path.dirname(w_plain), "training_metrics.csv"))))
        play = torch.load(w_head)
        check("export: 4 outputs and promo_loss with the head, 3 and no promo_loss without",
              len(oh) == 4 and tuple(oh[3].shape) == (2, 8, 3, 4) and len(op) == 3
              and rows_head[0][-1] == "promo_loss" and float(rows_head[1][-1]) > 0
              and rows_plain[0] == ["cycle", "epoch", "lr", "total_loss", "policy_loss", "value_loss", "avg_grad_norm"]
              and any(k.startswith("promo_head.") for k in play),
              f"CSV head {rows_head[0][-1]}={rows_head[1][-1]}")
        # a checkpoint the network does not match stops the training (on
        # copies: a run that went on would overwrite the weights checked below)
        stops = []
        for name, with_head, weights in (("head_ckpt_no_head", False, w_head), ("no_head_ckpt_head", True, w_plain)):
            weights_dir = os.path.join(tmp, f"w_{name}")
            shutil.copytree(os.path.dirname(weights), weights_dir)
            r, _ = export(name, with_head, weights_dir=weights_dir)
            stops.append(r.returncode != 0 and "PLAZ_UNDERPROMOTION" in r.stdout + r.stderr)
        check("export: a checkpoint with another head stops the training, both ways", all(stops), str(stops))

    # ---------------------------------------------------------------- 5. parity
    parity_bin = os.path.join(BUILD, "promo_parity")
    if exported and os.path.exists(parity_bin):
        fens = ["n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
                "r3k2r/1P6/8/8/8/8/1p6/R3K2R w KQkq - 0 1", "r3k2r/1P6/8/8/8/8/1p6/R3K2R b KQkq - 0 1",
                "8/8/8/8/7r/K1k5/1p5r/8 b - - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
        fen_file = os.path.join(tmp, "fens.txt")
        open(fen_file, "w").write("\n".join(fens) + "\n")

        def parity(weights, label):
            out = os.path.join(tmp, f"parity_{label}")
            os.makedirs(out)
            r = subprocess.run([parity_bin, weights.replace(".pt", "_jit.pt"), fen_file, out], capture_output=True,
                               text=True, timeout=600, env=ENV)
            if r.returncode != 0:
                print(r.stdout, r.stderr[-2000:])
                return None
            n = len(fens)
            feats = np.fromfile(os.path.join(out, "features.bin"), dtype=np.float32).reshape(n, 105, 8, 8)
            raw = np.fromfile(os.path.join(out, "raw.bin"), dtype=np.float32).reshape(n, 64 + 4096 + 1 + 96)
            priors = [ln.split() for ln in open(os.path.join(out, "priors.txt"))]
            return feats, raw, priors, open(os.path.join(out, "head.txt")).read().strip()

        def expected_priors(outs, k, moves, has_head):
            """Priors of the listed moves from PyTorch's outputs: canonical squares
            (ranks flipped with Black to move), from x to|from x piece|promotion."""
            black = fens[k].split()[1] == "b"
            lf = torch.log_softmax(outs[0][k], 0)
            ld = torch.log_softmax(outs[1][k], 1)
            lp = torch.log_softmax(outs[3][k], 2) if has_head else None
            logp = []
            for uci in moves:
                fc, fr, tc, tr = ord(uci[0]) - 97, int(uci[1]) - 1, ord(uci[2]) - 97, int(uci[3]) - 1
                if black:
                    fr, tr = 7 - fr, 7 - tr
                i, j = fr * 8 + fc, tr * 8 + tc
                v = float(lf[i] + ld[i, j])
                if len(uci) == 5:
                    piece = "qrbn".index(uci[4])
                    if has_head:
                        v += float(lp[fc, tc - fc + 1, piece])
                    elif piece != 0:
                        v = -1e30
                logp.append(v)
            logp = np.array(logp)
            e = np.exp(logp - logp.max())
            return e / e.sum()

        for label, weights, has_head in (("head", w_head, True), ("plain", w_plain, False)):
            res = parity(weights, label)
            if res is None:
                check(f"parity ({label}): promo_parity runs", False)
                continue
            feats, raw, priors, head_txt = res
            jit = torch.jit.load(weights.replace(".pt", "_jit.pt"))
            with torch.no_grad():
                outs = jit(torch.from_numpy(feats))
            torch_raw = np.concatenate([outs[0].numpy(), outs[1].reshape(len(fens), -1).numpy(),
                                        outs[2].reshape(len(fens), 1).numpy(),
                                        (outs[3].reshape(len(fens), -1).numpy() if has_head
                                         else np.zeros((len(fens), 96), dtype=np.float32))], axis=1)
            raw_diff = float(np.abs(torch_raw - raw).max())
            worst, n_promo, n_moves = 0.0, [0, 0], 0
            for k in range(len(fens)):
                rows = [p for p in priors if int(p[0]) == k]
                moves, got = [p[1] for p in rows], np.array([float(p[2]) for p in rows])
                want = expected_priors(outs, k, moves, has_head)
                worst = max(worst, float(np.abs(got - want).max()))
                n_moves += len(moves)
                n_promo[fens[k].split()[1] == "b"] += sum(len(m) == 5 for m in moves)
            check(f"parity ({label}): the engine reads the network as PyTorch, priors included",
                  head_txt == ("yes" if has_head else "no") and raw_diff < 1e-4 and worst < 1e-5
                  and n_promo[0] > 0 and n_promo[1] > 0,
                  f"{n_moves} moves ({n_promo[0]} White, {n_promo[1]} Black promotion moves); largest difference: "
                  f"raw outputs {raw_diff:.1e}, priors {worst:.1e}")
    else:
        print("parity: skipped, " + ("no export" if not exported else f"no {parity_bin} (LibTorch build)"))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("promotion head: all passed" if not failed else f"promotion head: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
