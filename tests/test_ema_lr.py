"""Behavior test of the EMA kept across cycles (train.py) and of the
learning-rate schedule over the run (conductor.py).

  1. restore_ema: after restoring saved EMA weights, one update gives
     decay * saved + (1 - decay) * raw, not the raw weights (which is what a
     fresh AveragedModel with n_averaged == 0 gives).
  2. lr_for_cycle with CONDUCTOR_CYCLES=50: LR_BASE through the warmup,
     cosine decay to LR_FLOOR at the last cycle, never increasing.

Needs PyTorch. Exit code 0 = all passed. usage: python tests/test_ema_lr.py
"""
import importlib.util
import os
import sys
import tempfile

import torch
from torch.optim.swa_utils import AveragedModel

os.environ["CONDUCTOR_CYCLES"] = "50"
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(tempfile.mkdtemp(prefix="ema_lr_test_"))
sys.path.insert(0, repo)
import train  # noqa: E402

failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


d = train.EMA_DECAY
net = torch.nn.Linear(3, 2)
with torch.no_grad():
    net.weight.fill_(1.0)
saved = {k: torch.full_like(v, -1.0) for k, v in net.state_dict().items()}


def fresh():
    return AveragedModel(net, avg_fn=lambda avg, p, n: avg * d + p * (1.0 - d))


old = fresh()
for k, v in saved.items():
    old.module.state_dict()[k].copy_(v)
old.update_parameters(net)
old_w = old.module.weight.detach().clone()

new = fresh()
n = train.restore_ema(new, saved)
new.update_parameters(net)
new_w = new.module.weight.detach().clone()
want = d * -1.0 + (1.0 - d) * 1.0
check("old restore: the first update threw the EMA away", torch.allclose(old_w, torch.ones_like(old_w)),
      f"weight {old_w.flatten()[0].item():.4f} (raw 1.0)")
check("restore_ema: the first update averages", n == len(saved) and torch.allclose(new_w, torch.full_like(new_w, want)),
      f"{n} tensors, weight {new_w.flatten()[0].item():.4f} (want {want:.4f})")

spec = importlib.util.spec_from_file_location("conductor", os.path.join(repo, "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
lrs = [c.lr_for_cycle(k) for k in range(1, 51)]
hold = c.LR_HOLD_CYCLES
check("lr: base through the warmup", all(abs(x - c.LR_BASE) < 1e-12 for x in lrs[:hold]),
      f"hold {hold} cycles at {c.LR_BASE}")
check("lr: floor at the last cycle", abs(lrs[-1] - c.LR_FLOOR) < 1e-12, f"cycle 50: {lrs[-1]:.2e}")
check("lr: never increases", all(b <= a + 1e-15 for a, b in zip(lrs, lrs[1:])),
      " ".join(f"c{k}={c.lr_for_cycle(k):.1e}" for k in (15, 20, 30, 40, 45, 50)))

print("\nAll EMA and learning-rate checks passed." if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
