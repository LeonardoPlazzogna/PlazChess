"""Two builds of the engine, in turns (A B, B A, ...), on the same positions:
the search time of each (the "time" of its final info line) and whether they
choose the same moves. Turns, because a laptop's speed drifts as it warms up.
    python uci/tests/speed_ab.py <engineA> <engineB> <network.onnx> [rounds] [nodes]
"""
import subprocess, sys

a, b, net = sys.argv[1:4]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
nodes = int(sys.argv[5]) if len(sys.argv) > 5 else 400
GAME = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6a5 b3c2 c7c5".split()
POSITIONS = [GAME[:k] for k in (0, 4, 8, 12, 16, 20)]


def run(exe):
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()

    def until(prefix):
        last_info = None
        for line in p.stdout:
            if line.startswith("info depth"):
                last_info = line
            if line.startswith(prefix):
                return line.strip(), last_info
        raise SystemExit(f"{exe} closed")

    send("uci"); until("uciok")
    send("setoption name Threads value 4")
    send(f"setoption name Network value {net}")
    send("isready"); until("readyok")
    total_ms, moves = 0.0, []
    for moves_before in POSITIONS:
        send("ucinewgame")
        send("position startpos" + (" moves " + " ".join(moves_before) if moves_before else ""))
        send(f"go nodes {nodes}")
        best, info = until("bestmove")
        moves.append(best.split()[1])
        total_ms += float(info.split(" time ")[1].split()[0])
    send("quit"); p.wait()
    return total_ms / 1000.0, moves


times = {a: [], b: []}
same = True
for r in range(rounds):
    order = (a, b) if r % 2 == 0 else (b, a)
    got = {}
    for exe in order:
        s, moves = run(exe)
        times[exe].append(s)
        got[exe] = moves
        print(f"round {r + 1}: {exe:60s} {s:6.2f} s  {' '.join(moves)}", flush=True)
    same = same and got[a] == got[b]
ta, tb = sum(times[a]) / rounds, sum(times[b]) / rounds
print(f"A {ta:.2f} s, B {tb:.2f} s on average: B/A = {tb / ta:.3f}; same moves in every round: {same}")
