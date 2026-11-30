"""One position, the search with the mate solver and the moves-left option
off, each on its own, and both: the move and the score of each.
    python uci/tests/probe_options.py <engine> <network.onnx> <nodes> <moves...>
(the moves from the start position, in UCI notation)
"""
import subprocess, sys

exe, net, nodes, moves = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
CONFIGS = [("off", "false", "false"), ("solver", "true", "false"), ("moves-left", "false", "true"),
           ("both", "true", "true")]
for name, solver, ml in CONFIGS:
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
    def until(prefix):
        last = None
        for line in p.stdout:
            if line.startswith("info depth"): last = line.strip()
            if line.startswith(prefix): return line.strip(), last
    send("uci"); until("uciok")
    send(f"setoption name Network value {net}")
    send(f"setoption name MateSolver value {solver}")
    send(f"setoption name MovesLeft value {ml}")
    send("isready"); until("readyok")
    send("position startpos moves " + " ".join(moves)); send(f"go nodes {nodes}")
    best, info = until("bestmove")
    send("quit"); p.wait()
    score = info.split(" score ")[1].split(" pv ")[0] if info else "?"
    sims = info.split(" nodes ")[1].split()[0] if info else "?"
    pv = info.split(" pv ")[1] if info else ""
    print(f"{name:11s} {best.split()[1]:6s} score {score:10s} {sims:>5} simulations, line {pv}", flush=True)
