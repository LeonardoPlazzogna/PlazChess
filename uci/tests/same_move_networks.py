"""Do the full network (32 bits) and the light one (16 bits) play the same
move with the engine's own search? 200 positions of LR1's ladder games, each
given with the moves that led to it, "go nodes 600" (the ladder's search,
early stop included) for both, in two engines side by side. Deterministic: the
search is bounded by simulations, not by time.
    python uci/tests/same_move_networks.py <engine> <full.onnx> <light.onnx> <ladder_games.json> <out.json> [n] [first]
(first: start from that position of the n, counted from 1, to look at one again)
"""
import json, random, subprocess, sys, threading

exe, full, light, games_file, out = sys.argv[1:6]
n = int(sys.argv[6]) if len(sys.argv) > 6 else 200
first = int(sys.argv[7]) if len(sys.argv) > 7 else 1
games = json.load(open(games_file))
rng = random.Random(0)
positions = []
while len(positions) < n:
    g = rng.choice(games)
    k = rng.randrange(len(g["moves"]))  # the moves played before; the next one is the engine's to choose
    positions.append({"level": g["level"], "file": g["file"], "round": g["round"], "ply": k, "moves": g["moves"][:k]})


class Engine:
    def __init__(self, net):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.until("uciok")
        self.send("setoption name Threads value 4")
        self.send(f"setoption name Network value {net}")
        self.send("isready"); self.until("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, prefix, stray=None):
        last = None
        for line in self.p.stdout:
            if line.startswith("info depth"):
                last = line.strip()
            if line.startswith(prefix):
                return line.strip(), last
            if stray is not None and line.startswith("bestmove"):
                stray.append(line.strip())
        raise SystemExit("the engine closed")

    def move(self, moves):
        # in step with the engine before each search, as chess programs are:
        # "isready" is answered after everything before it, so a move the
        # engine sent without being asked shows up here instead of being
        # taken for the next position's
        self.send("ucinewgame")
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        stray = []
        self.send("isready"); self.until("readyok", stray)
        self.send("go nodes 600")
        best, info = self.until("bestmove")
        score = info.split(" score ")[1].split(" pv ")[0] if info else ""
        return best.split()[1], score, stray


a, b = Engine(full), Engine(light)
same = strays = 0
for i, pos in enumerate(positions):
    if i + 1 < first:
        continue
    got = {}
    threads = [threading.Thread(target=lambda e=e, k=k: got.__setitem__(k, e.move(pos["moves"]))) for e, k in ((a, "full"), (b, "light"))]
    for t in threads: t.start()
    for t in threads: t.join()
    pos["full"], pos["light"] = got["full"][:2], got["light"][:2]
    pos["stray"] = got["full"][2] + got["light"][2]
    strays += len(pos["stray"])
    pos["same"] = got["full"][0] == got["light"][0]
    same += pos["same"]
    print(f"{i + 1:3d}/{n} level {pos['level']} ply {pos['ply']:3d}: full {got['full'][0]} ({got['full'][1]}), "
          f"light {got['light'][0]} ({got['light'][1]}){'' if pos['same'] else '  DIFFERENT'}"
          f"{'  STRAY ' + str(pos['stray']) if pos['stray'] else ''}  [{same} same so far]", flush=True)
for e in (a, b):
    e.send("quit"); e.p.wait()
done = n - first + 1
json.dump({"positions": positions[first - 1:], "same": same, "n": done, "stray": strays}, open(out, "w"))
print(f"the same move in {same} positions out of {done}; moves sent without being asked: {strays}")
