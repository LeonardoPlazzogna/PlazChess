"""Drives the engine through a UCI session, prints what it says and checks
what a chess program relies on; exits with an error at the first failure.
    python uci/tests/uci_session.py [engine]      (default uci/build/plazchess.exe)
"""
import os, subprocess, sys, time, threading, queue

# the engine given, or this folder's build (from any working folder)
exe = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "plazchess.exe"))
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
q = queue.Queue()
threading.Thread(target=lambda: [q.put(l.rstrip()) for l in p.stdout], daemon=True).start()
t0 = time.time()
failures = []

def send(s):
    print(f"{time.time()-t0:7.2f} > {s}")
    p.stdin.write(s + "\n"); p.stdin.flush()

def until(prefix, timeout=300, seen=None):
    end = time.time() + timeout
    while time.time() < end:
        try:
            l = q.get(timeout=end - time.time())
        except queue.Empty:
            break
        print(f"{time.time()-t0:7.2f} < {l}")
        if seen is not None:
            seen.append(l)
        if l.startswith(prefix):
            return l
    raise SystemExit(f"FAILED: no {prefix!r} within {timeout}s")

def check(ok, what):
    print(("  ok: " if ok else "  FAILED: ") + what)
    if not ok:
        failures.append(what)

send("uci"); until("uciok")
send("isready"); until("readyok")
send("ucinewgame"); send("position startpos"); send("go nodes 600"); b1 = until("bestmove").split()[1]
send(f"position startpos moves {b1} e7e5"); send("go wtime 60000 btime 60000 winc 1000 binc 1000"); b2 = until("bestmove").split()[1]

# "go movetime": the move within the time, with the overhead to spare
send(f"position startpos moves {b1} e7e5 {b2} b8c6"); a = time.time(); send("go movetime 1500"); until("bestmove")
check(time.time() - a < 1.8, f"go movetime 1500 answered in {time.time() - a:.2f} s")
send("isready"); until("readyok")

# "go" twice on the same position: the same side moves, and the same move
send("position startpos"); send("go nodes 64"); g1 = until("bestmove").split()[1]
send("go nodes 64"); g2 = until("bestmove").split()[1]
check(g1 == g2 and g1[1] in "12", f"go twice without position: {g1} then {g2}, both White's")

# the Lucena position given by FEN: no history
send("position fen 1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1"); send("go nodes 300"); until("bestmove")

# go infinite: lines while it searches, isready answered, and stop at once
lines = []
send("position startpos moves e2e4 c7c5"); send("go infinite"); time.sleep(0.5); send("isready"); until("readyok", seen=lines)
time.sleep(2.5)
while not q.empty():
    lines.append(q.get()); print(f"{time.time()-t0:7.2f} < {lines[-1]}")
check(sum(l.startswith("info depth") for l in lines) >= 2, "go infinite reports its line while it searches")
a = time.time(); send("stop"); until("bestmove")
check(time.time() - a < 0.6, f"stop answered in {time.time() - a:.2f} s")

# an underpromotion position
send("position fen 8/1P6/8/8/8/8/k7/2K5 w - - 0 1 moves"); send("go nodes 200"); until("bestmove")

# quit in the middle of a search
send("position startpos"); send("go infinite"); time.sleep(1.0)
a = time.time(); send("quit"); p.wait(timeout=20)
check(time.time() - a < 1.0, f"quit during a search: closed in {time.time() - a:.2f} s, exit {p.returncode}")

print("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
