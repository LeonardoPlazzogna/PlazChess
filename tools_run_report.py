"""Run report for a PlazChess run folder: learning, game endings and timings,
from the files the conductor writes, and the hardware if a log of it is given
(a CSV with the columns time as YYYY-mm-dd_HH:MM:SS, cpu_c, gpu_c and
ram_used_gb). Usage:
    python tools_run_report.py <run folder> out.png [hardware.csv]"""
import csv
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = os.path.expanduser(sys.argv[1])
out = sys.argv[2]
mon_path = os.path.expanduser(sys.argv[3]) if len(sys.argv) > 3 else None

summary = list(csv.DictReader(open(os.path.join(run, "saved_games_pgn", "cycle_summary.csv"))))
metrics = list(csv.DictReader(open(os.path.join(run, "weights", "training_metrics.csv"))))
log = open(os.path.join(run, "conductor_stdout.log"), encoding="utf-8", errors="replace").read().splitlines()

# --- per-cycle phase times and game endings, from the timestamped log lines
ts = lambda line: datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
phase_start, phases = {}, defaultdict(dict)
endings = {}
for line in log:
    # phase START lines only ("ARENA cycle=N -> {...}" is the arena's result)
    m = re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[conductor\] (EXPLORE|TRAIN|ARENA) cycle=(\d+) (backend|window)=",
                 line)
    if m:
        phase_start[(int(m.group(2)), m.group(1))] = ts(line)
    m = re.search(r"\[selfplay_engine\] EXPLORE cycle=(\d+) games=(\d+) samples=(\d+) \((.*)\)", line)
    if m:
        c = int(m.group(1))
        kv = dict(x.split("=") for x in m.group(4).split())
        endings[c] = {k: int(v) for k, v in kv.items()}
        endings[c]["samples"] = int(m.group(3))
        endings[c]["games"] = int(m.group(2))
for (c, ph), t0 in phase_start.items():
    nxt = {"EXPLORE": "TRAIN", "TRAIN": "ARENA"}.get(ph)
    end = phase_start.get((c, nxt)) if nxt else None
    if end is None:  # last phase of the cycle: until the cycle summary timestamp
        row = next((r for r in summary if int(r["cycle"]) == c), None)
        end = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S") if row else None
    if end:
        phases[c][ph] = (end - t0).total_seconds() / 60

cycles = [int(r["cycle"]) for r in summary]
fig, ax = plt.subplots(3, 2, figsize=(15, 13), dpi=110)
fig.suptitle(f"PlazChess run: {os.path.basename(run.rstrip('/'))} — {len(summary)} cycles, "
             f"{sum(float(r['dur_min']) for r in summary) / 60:.1f} h", fontsize=14, x=0.01, ha="left")

# 1. anchored ELO
a = ax[0][0]
pts = [(int(r["cycle"]), float(r["anchored_elo"]), float(r["anchored_elo_lo"]), float(r["anchored_elo_hi"]))
       for r in summary if r.get("anchored_elo")]
if pts:
    c_, e, lo, hi = zip(*pts)
    a.errorbar(c_, e, yerr=[[x - y for x, y in zip(e, lo)], [y - x for x, y in zip(e, hi)]],
               fmt="o-", color="#2a78d6", capsize=4)
else:
    a.text(0.5, 0.5, "measured every 10 cycles", transform=a.transAxes, ha="center", color="#898781")
a.axhline(0, color="#898781", lw=1, ls="--")
a.set_title("Strength vs fixed anchors (anchored ELO, 95% CI)", loc="left")
a.set_xlabel("cycle")

# 2. training loss
a = ax[0][1]
mc = [int(r["cycle"]) for r in metrics]
a.plot(mc, [float(r["policy_loss"]) for r in metrics], "o-", color="#2a78d6", label="policy loss")
a.plot(mc, [float(r["value_loss"]) for r in metrics], "o-", color="#eb6834", label="value loss")
a.set_title("Training loss per cycle", loc="left")
a.set_xlabel("cycle")
a.legend(frameon=False)

# 3. arena score
a = ax[1][0]
ac = [(int(r["cycle"]), (int(r["arena_wa"]) + 0.5 * int(r["arena_draws"])) /
       max(1, int(r["arena_wa"]) + int(r["arena_draws"]) + int(r["arena_wl"])), r["promote"])
      for r in summary if r.get("arena_wa")]
if ac:
    a.bar([x[0] for x in ac], [x[1] for x in ac],
          color=["#1baf7a" if x[2] == "1" else "#c3c2b7" for x in ac])
a.axhline(0.53, color="#e34948", lw=1, ls="--", label="promotion threshold 0.53")
a.axhline(0.5, color="#898781", lw=1)
a.set_ylim(0, 1)
a.set_title("Arena score, candidate vs champion (green = promoted)", loc="left")
a.set_xlabel("cycle")
a.legend(frameon=False, loc="lower right")

# 4. how explore games end
a = ax[1][1]
keys = [("checkmate", "#2a78d6"), ("ply_limit", "#c3c2b7"), ("tablebase", "#1baf7a"), ("resign", "#eb6834"),
        ("threefold_rep", "#e87ba4"), ("quickdraw", "#eda100"), ("stalemate", "#4a3aa7"), ("50move", "#008300")]
ec = sorted(endings)
bottom = [0] * len(ec)
for k, col in keys:
    vals = [endings[c].get(k, 0) / endings[c]["games"] * 100 for c in ec]
    if any(vals):
        a.bar(ec, vals, bottom=bottom, color=col, label=k)
        bottom = [b + v for b, v in zip(bottom, vals)]
a.set_title("How explore games end (% of games)", loc="left")
a.set_xlabel("cycle")
a.legend(frameon=False, fontsize=8, ncol=2)

# 5. minutes per phase
a = ax[2][0]
pc = sorted(phases)
bottom = [0] * len(pc)
for ph, col in (("EXPLORE", "#2a78d6"), ("TRAIN", "#eb6834"), ("ARENA", "#1baf7a")):
    vals = [phases[c].get(ph, 0) for c in pc]
    a.bar(pc, vals, bottom=bottom, color=col, label=ph.lower())
    bottom = [b + v for b, v in zip(bottom, vals)]
a.set_title("Minutes per cycle, by phase", loc="left")
a.set_xlabel("cycle")
a.legend(frameon=False)

# 6. hardware
a = ax[2][1]
if mon_path and os.path.exists(mon_path):
    rows = list(csv.DictReader(open(mon_path)))
    t = [datetime.strptime(r["time"], "%Y-%m-%d_%H:%M:%S") for r in rows]
    a.plot(t, [float(r["cpu_c"]) for r in rows], color="#e34948", lw=1, label="CPU °C")
    a.plot(t, [float(r["gpu_c"]) for r in rows], color="#2a78d6", lw=1, label="GPU °C")
    a.plot(t, [float(r["ram_used_gb"]) for r in rows], color="#1baf7a", lw=1, label="RAM used GB")
    a.legend(frameon=False, fontsize=8)
    for lbl in a.get_xticklabels():  # not fig.autofmt_xdate(): it hides the other panels' x labels
        lbl.set_rotation(30)
        lbl.set_ha("right")
a.set_title("Temperatures and RAM", loc="left")

from matplotlib.ticker import MaxNLocator
for i, row in enumerate(ax):
    for j, a in enumerate(row):
        if (i, j) != (2, 1):  # every panel but the hardware one has cycles on x
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
        a.grid(axis="y", color="#e1e0d9")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(out)
print("saved", out)
