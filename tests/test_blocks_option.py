"""Behavior test of PLAZ_BLOCKS (the residual blocks of the trained network).

  1. 10 blocks by default; PLAZ_BLOCKS=13 gives 13.
  2. trunk_blocks counts the blocks of a state dict.
  3. check_same_blocks lets the same size through and stops on another one,
     with a message naming PLAZ_BLOCKS; weights without a trunk pass.
  4. run_training_cycle stops, instead of training from fresh weights, when
     the checkpoint has another number of blocks (a 10-block checkpoint, the
     trainer at 13).

Needs PyTorch. Exit code 0 = all passed. usage: python tests/test_blocks_option.py
"""
import importlib
import os
import sys
import tempfile

import numpy as np
import torch

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from model import PolicyValueNet  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def load_train(blocks=None):
    os.environ.pop("PLAZ_BLOCKS", None)
    if blocks is not None:
        os.environ["PLAZ_BLOCKS"] = str(blocks)
    import train
    return importlib.reload(train)


default_blocks = load_train().N_BLOCKS  # read now: reload reuses the same module
t13 = load_train(13)
check("10 blocks by default, PLAZ_BLOCKS=13 gives 13", (default_blocks, t13.N_BLOCKS) == (10, 13))

sd10 = PolicyValueNet(in_planes=105, n_blocks=10).state_dict()
sd13 = PolicyValueNet(in_planes=105, n_blocks=13).state_dict()
check("trunk_blocks counts the blocks", (t13.trunk_blocks(sd10), t13.trunk_blocks(sd13), t13.trunk_blocks({})) == (10, 13, 0))

try:
    t13.check_same_blocks(sd13, "same.pt")
    t13.check_same_blocks({"head.weight": torch.zeros(1)}, "no_trunk.pt")
    check("same size and weights without a trunk go through", True)
except SystemExit as e:
    check("same size and weights without a trunk go through", False, str(e))
try:
    t13.check_same_blocks(sd10, "old.pt")
    check("another size stops", False, "it went through")
except SystemExit as e:
    check("another size stops", "10 residual blocks" in str(e) and "PLAZ_BLOCKS" in str(e), str(e))

with tempfile.TemporaryDirectory() as tmp:
    n = 40
    d = os.path.join(tmp, "cycle_1")
    os.makedirs(d)
    f = os.path.join(d, "dataset_explore_thread0_c1.npz")
    np.savez(f, X=(np.random.default_rng(0).random((n, 105, 8, 8)) < 0.1).astype(np.float32),
             PF=np.full((n, 64), 1 / 64, np.float32), PD=np.full((n, 64, 64), 1 / 64, np.float32),
             Z=np.ones(n, np.float32), M=np.ones(n, np.float32), Q=np.zeros(n, np.float32))
    weights = os.path.join(tmp, "policy_value_net.pt")
    torch.save({"cycle": 1, "model_state_dict": sd10}, weights.replace(".pt", "_checkpoint.pt"))
    try:
        t13.run_training_cycle([f], weights, 1, batch_size=16, base_lr=1e-3, device="cpu", current_cycle=2)
        check("run_training_cycle stops on a checkpoint of another size", False, "it trained")
    except SystemExit as e:
        check("run_training_cycle stops on a checkpoint of another size", "PLAZ_BLOCKS" in str(e), str(e))
os.environ.pop("PLAZ_BLOCKS", None)

print("blocks option: all passed" if not failed else f"blocks option: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
