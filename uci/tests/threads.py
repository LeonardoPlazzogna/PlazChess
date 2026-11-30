"""Simulations per second for several values of the Threads option.
    python uci/tests/threads.py <engine> 1 2 4 8 ...
"""
import subprocess, sys, re

exe, counts = sys.argv[1], sys.argv[2:]
for n in counts:
    cmds = f"uci\nsetoption name Threads value {n}\nisready\nposition startpos moves d2d4 g8f6 c2c4 e7e6\ngo nodes 400\nisready\nquit\n"
    out = subprocess.run([exe], input=cmds, capture_output=True, text=True, timeout=600).stdout
    warm = re.search(r"about (\d+) simulations", out)
    nps = re.search(r"info depth 1 nodes (\d+) nps (\d+) time (\d+)", out)
    print(f"Threads {n:>2}: warm-up {warm.group(1) if warm else '?'} sim/s; search {nps.group(1)} sims in {nps.group(3)} ms = {nps.group(2)} sim/s")
