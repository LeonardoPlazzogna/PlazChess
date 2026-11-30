"""How often do the mate solver and the moves-left option, both on, change the
move in ordinary positions? The same 200 positions of LR1's ladder games as
uci/tests/same_move_networks.py (seed 0), the same network for both engines,
"go nodes 600", one engine with both options off and one with both on.
Deterministic: bounded by simulations.
    python uci/tests/same_move_options.py <engine> <network.onnx> <network.onnx> <ladder_games.json> <out.json> [n] [first]
(the network twice, so that the command reads like same_move_networks.py)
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
    def __init__(self, net, options=False):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.until("uciok")
        self.send("setoption name Threads value 4")
        self.send(f"setoption name Network value {net}")
        if options:
            self.send("setoption name MateSolver value true")
            self.send("setoption name MovesLeft value true")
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


a, b = Engine(full), Engine(light, options=True)
same = strays = 0
for i, pos in enumerate(positions):
    if i + 1 < first:
        continue
    got = {}
    threads = [threading.Thread(target=lambda e=e, k=k: got.__setitem__(k, e.move(pos["moves"]))) for e, k in ((a, "off"), (b, "on"))]
    for t in threads: t.start()
    for t in threads: t.join()
    pos["off"], pos["on"] = got["off"][:2], got["on"][:2]
    pos["stray"] = got["off"][2] + got["on"][2]
    strays += len(pos["stray"])
    pos["same"] = got["off"][0] == got["on"][0]
    same += pos["same"]
    print(f"{i + 1:3d}/{n} level {pos['level']} ply {pos['ply']:3d}: off {got['off'][0]} ({got['off'][1]}), "
          f"on {got['on'][0]} ({got['on'][1]}){'' if pos['same'] else '  DIFFERENT'}"
          f"{'  STRAY ' + str(pos['stray']) if pos['stray'] else ''}  [{same} same so far]", flush=True)
for e in (a, b):
    e.send("quit"); e.p.wait()
done = n - first + 1
json.dump({"positions": positions[first - 1:], "same": same, "n": done, "stray": strays}, open(out, "w"))
print(f"the same move in {same} positions out of {done}; moves sent without being asked: {strays}")
