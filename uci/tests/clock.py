"""A game against itself on a clock, to see whether the engine keeps to its
time; optionally with other programs keeping the processor busy (busy
processes), the way another engine or a browser would.
    python uci/tests/clock.py <engine> [minutes] [increment_s] [busy_processes] [plies]
    (default 3 minutes + 2 s, no load, 60 plies)
"""
import multiprocessing, re, subprocess, sys, time


def busy():
    while True:
        pass


if __name__ == "__main__":
    exe = sys.argv[1]
    base = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    inc = int(float(sys.argv[3]) * 1000) if len(sys.argv) > 3 else 2000
    load = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    plies = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    hogs = [multiprocessing.Process(target=busy, daemon=True) for _ in range(load)]
    for h in hogs:
        h.start()
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def send(s):
        p.stdin.write(s + "\n"); p.stdin.flush()

    last = {"info": ""}

    def until(prefix):
        while True:
            l = p.stdout.readline().rstrip()
            if l.startswith("info depth"):
                last["info"] = l
            if l.startswith(prefix):
                return l

    send("uci"); until("uciok"); send("isready"); until("readyok"); send("ucinewgame")
    clock = [base * 60000.0, base * 60000.0]
    lowest = min(clock)
    moves = []
    longest = 0.0
    for ply in range(plies):
        side = ply % 2
        send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        t = time.time()
        send(f"go wtime {int(clock[0])} btime {int(clock[1])} winc {inc} binc {inc}")
        best = until("bestmove").split()[1]
        used = (time.time() - t) * 1000
        longest = max(longest, used)
        clock[side] -= used
        lowest = min(lowest, clock[side])
        clock[side] += inc
        m = re.search(r"nodes (\d+)", last["info"])
        if ply % 6 == 0 or best == "0000" or clock[side] < inc:
            print(f"ply {ply + 1:2d} {best:6s} {m.group(1) if m else '?':>5} sims in {used:6.0f} ms; "
                  f"clocks {clock[0] / 1000:6.1f} s {clock[1] / 1000:6.1f} s", flush=True)
        if best == "0000":
            break
        moves.append(best)
    send("quit")
    for h in hogs:
        h.terminate()
    print(f"{base:g} min + {inc / 1000:g} s, {load} busy processes, {len(moves)} plies: final clocks "
          f"{[round(c / 1000, 1) for c in clock]}, lowest {lowest / 1000:.1f} s, longest move {longest / 1000:.1f} s; "
          f"{'NO LOSS ON TIME' if lowest > 0 else 'LOST ON TIME'}")
