"""A long "go infinite": one tree growing toward 500,000 simulations. Every minute: the simulations
so far, the engine's memory (Windows working set and private bytes), the
lines it printed; then "stop" (how fast the move comes), "isready", and a
short ordinary search afterwards.
    python uci/tests/long_analysis.py <engine> <network.onnx> [minutes]
"""
import subprocess, sys, threading, queue, time

exe, net = sys.argv[1], sys.argv[2]
minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 30
# a middlegame of the ladder (cycle 500 against level 2600), with its moves
MOVES = ("d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 b1c3 c7c6 c1g5 b8d7 c4d5 e6d5 e2e3 f8d6 f1d3 h7h6 g5h4 a7a6 "
         "e1g1 d6e7 d1c2 f6h5 h4e7 d8e7 f1e1 e8g8 e3e4 d5e4 c3e4 h5f6").split()

p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
q = queue.Queue()
threading.Thread(target=lambda: [q.put((time.time(), l.rstrip())) for l in p.stdout], daemon=True).start()


def send(s):
    p.stdin.write(s + "\n"); p.stdin.flush()


def until(prefix, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            t, l = q.get(timeout=max(0.01, end - time.time()))
        except queue.Empty:
            break
        if l.startswith(prefix):
            return t, l
    raise SystemExit(f"FAILED: no {prefix!r} within {timeout} s")


def memory_mb(pid):
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"$p = Get-Process -Id {pid}; \"$($p.WorkingSet64) $($p.PrivateMemorySize64)\""],
                         capture_output=True, text=True).stdout.split()
    return [int(x) / 1e6 for x in out] if len(out) == 2 else [float("nan")] * 2


send("uci"); until("uciok")
send(f"setoption name Network value {net}")
send("isready"); until("readyok")
print(f"before the search: working set {memory_mb(p.pid)[0]:.0f} MB", flush=True)
send("ucinewgame"); send("position startpos moves " + " ".join(MOVES)); send("go infinite")
t0 = time.time()
lines, last = 0, ""
for minute in range(1, int(minutes) + 1):
    while time.time() < t0 + 60 * minute:
        try:
            _, l = q.get(timeout=1)
        except queue.Empty:
            continue
        if l.startswith("info depth"):
            lines += 1
            last = l
    ws, priv = memory_mb(p.pid)
    nodes = last.split(" nodes ")[1].split()[0] if last else "?"
    pv = last.split(" pv ")[1] if " pv " in last else ""
    print(f"{minute:3d} min: {nodes:>7} simulations, working set {ws:6.0f} MB, private {priv:6.0f} MB, "
          f"{lines} lines so far, best line {pv}", flush=True)
a = time.time(); send("stop"); t, best = until("bestmove")
print(f"stop: {best} after {t - a:.2f} s", flush=True)
send("isready"); t, _ = until("readyok"); print(f"isready answered in {t - a:.2f} s from stop")
send("position startpos moves e2e4"); send("go nodes 100"); _, b = until("bestmove")
print(f"an ordinary search afterwards: {b}")
send("quit"); p.wait(timeout=30)
print(f"exit {p.returncode}")
