"""Plays the engine against itself from the start, the way a chess program
drives it (position startpos moves ..., then go), and prints the moves: two
builds must give the same ones.
    python uci/tests/same_moves.py <engine> <network.onnx> [plies] [nodes]
"""
import subprocess, sys

exe, net = sys.argv[1], sys.argv[2]
plies = int(sys.argv[3]) if len(sys.argv) > 3 else 24
nodes = int(sys.argv[4]) if len(sys.argv) > 4 else 300
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

def send(s):
    p.stdin.write(s + "\n"); p.stdin.flush()

def until(prefix):
    for line in p.stdout:
        if line.startswith(prefix):
            return line.strip()
    raise SystemExit(f"the engine closed before {prefix!r}")

send("uci"); until("uciok")
send("setoption name Threads value 4")
send(f"setoption name Network value {net}")
send("isready"); until("readyok")
send("ucinewgame")
moves = []
for _ in range(plies):
    send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
    send(f"go nodes {nodes}")
    best = until("bestmove").split()[1]
    if best == "0000":
        break
    moves.append(best)
send("quit"); p.wait()
print(" ".join(moves))
