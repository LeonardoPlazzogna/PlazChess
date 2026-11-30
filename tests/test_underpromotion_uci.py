"""Underpromotions through UCI, the Stockfish games and the conductor.

  1. UCI mode (--mode uci, heuristic evaluator): with --underpromotion a game
     with b7xa8=N, then a move only a knight on a8 can make (Na8-c7+), is
     followed and searched; without the option "b7a8n" is refused.
  2. Games against Stockfish (uci-match) from the Lasker trap, 1.d4 d5 2.c4 e5
     3.dxe5 d4 4.e3 Bb4+ 5.Bd2 dxe3 6.Bxb4 exf2+ 7.Ke2, where Black's best is
     the underpromotion 7...fxg1=N+: with the option Stockfish's knight is
     played as a knight (the PGN has fxg1=N+), without it as a queen
     (fxg1=Q); no errors, the underpromotion counted both times.
  3. The Stockfish ladder passes --underpromotion to its games when
     PLAZ_UNDERPROMOTION=1, and not otherwise.
  4. The conductor: CONDUCTOR_UNDERPROMOTION=1 puts --underpromotion on the
     explore and arena command lines and turns on the training's promotion
     head (PLAZ_UNDERPROMOTION, also for the anchored evaluation and the
     ladder); off, none of it; a PLAZ_UNDERPROMOTION that disagrees stops it.

Parts needing Stockfish ($PLAZ_STOCKFISH or ~/stockfish/sf_19) are skipped,
saying so, without it.
usage: python tests/test_underpromotion_uci.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
ENGINE = os.path.join(repo, "engine_cpp", "build", "selfplay_engine")
# Stockfish: $PLAZ_STOCKFISH, or "stockfish" found on the PATH
STOCKFISH = os.environ.get("PLAZ_STOCKFISH", "stockfish")
UCI_ARGS = ["--mode", "uci", "--backend", "heuristic", "--n-simulations", "48",
            "--policy-temperature", "0", "--root-dirichlet-eps", "0", "--repetition-draw", "true"]
ENV = {k: v for k, v in os.environ.items() if k not in ("PLAZ_UNDERPROMOTION", "CONDUCTOR_UNDERPROMOTION")}
failed = []


def flag(args, name="--underpromotion"):
    return args[args.index(name) + 1] if name in args else None


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def session(commands, underpromotion):
    p = subprocess.run([ENGINE] + UCI_ARGS + ["--underpromotion", "true" if underpromotion else "false"],
                       input="\n".join(commands + ["quit"]) + "\n", capture_output=True, text=True, timeout=120)
    return [line for line in p.stdout.splitlines() if not line.startswith("[")], p.returncode


# $PLAZ_TMP for the temporary folder (large files), else the system's
tmp = tempfile.mkdtemp(prefix="underpromotion_uci_", dir=os.environ.get("PLAZ_TMP"))
try:
    # ---------------------------------------------------------------- 1. UCI mode
    knight = "position startpos moves e2e4 d7d5 e4d5 c7c6 d5c6 g8f6 c6b7 b8d7 b7a8n e7e6 a8c7"
    out, rc = session([knight, "go nodes 16"], True)
    best = [x for x in out if x.startswith("bestmove")]
    check("UCI mode: b7a8n, then Na8-c7+, followed and searched",
          rc == 0 and len(best) == 1 and best[0] != "bestmove 0000" and not any("illegal" in x for x in out),
          " | ".join(out))
    out, rc = session([knight, "go nodes 16"], False)
    refused = [x for x in out if x.startswith("info string illegal or unsupported move")]
    check("UCI mode without the option: b7a8n refused", len(refused) == 1 and "b7a8n" in refused[0],
          " | ".join(out))

    # ---------------------------------------------------------------- 2. Stockfish
    if os.path.exists(STOCKFISH):
        book = os.path.join(tmp, "lasker.txt")
        with open(book, "w") as f:
            f.write("d2d4 d7d5 c2c4 e7e5 d4e5 d5d4 e2e3 f8b4 c1d2 d4e3 d2b4 e3f2 e1e2  # Lasker trap, before fxg1=N+\n")

        def match(underpromotion):
            out = os.path.join(tmp, f"match_{underpromotion}")
            os.makedirs(out)
            p = subprocess.run([ENGINE, "--mode", "uci-match", "--backend", "heuristic", "--uci-engine", STOCKFISH,
                                "--uci-options", "Threads=1;Hash=16", "--uci-go", "nodes 20000",
                                "--n-games", "2", "--n-threads", "1", "--n-simulations", "32", "--max-plies", "80",
                                "--policy-temperature", "0", "--root-dirichlet-eps", "0",
                                "--book-file", book, "--book-plies", "13", "--save-pgn", "true", "--out-dir", out,
                                "--result-out", os.path.join(out, "result.json"),
                                "--underpromotion", "true" if underpromotion else "false"],
                               capture_output=True, text=True, timeout=1200)
            r = json.load(open(os.path.join(out, "result.json"))) if os.path.exists(os.path.join(out, "result.json")) else {}
            pgn = "".join(open(f).read() for f in glob.glob(os.path.join(out, "*.pgn")))
            return p.returncode, r, pgn

        rc, r, pgn = match(True)
        check("Stockfish's fxg1=N+ played as a knight with the option",
              rc == 0 and r.get("errors") == 0 and r.get("underpromotions", 0) >= 1 and "fxg1=N+" in pgn,
              f"errors {r.get('errors')}, underpromotions {r.get('underpromotions')}, "
              f"fxg1=N+ in the PGN: {'fxg1=N+' in pgn}")
        rc, r, pgn = match(False)
        check("... and as a queen without it",
              rc == 0 and r.get("errors") == 0 and r.get("underpromotions", 0) >= 1 and "fxg1=Q" in pgn
              and "fxg1=N" not in pgn,
              f"errors {r.get('errors')}, underpromotions {r.get('underpromotions')}, fxg1=Q in the PGN: {'fxg1=Q' in pgn}")
    else:
        print(f"Stockfish games: skipped, no {STOCKFISH}")

    # ---------------------------------------------------------------- 3. ladder
    probe = os.path.join(tmp, "ladder_probe.py")
    with open(probe, "w") as f:
        f.write('''import json, os, sys, types
sys.path.insert(0, sys.argv[1])
import stockfish_ladder as sl
seen = []
def fake_run(cmd, **kw):
    seen.append(cmd)
    out = cmd[cmd.index("--result-out") + 1]
    json.dump({"wins": 1, "draws": 0, "losses": 1, "errors": 0}, open(out, "w"))
    return types.SimpleNamespace(returncode=0)
sl.subprocess.run = fake_run
args = types.SimpleNamespace(out=sys.argv[2], nodes=1, games=2, threads=1, sims=8, label="probe")
sl.play_level("net_jit.pt", 1700, args)
print(json.dumps(seen[0]))
''')

    def ladder_cmd(env_value):
        env = dict(ENV)
        if env_value is not None:
            env["PLAZ_UNDERPROMOTION"] = env_value
        out = os.path.join(tmp, f"ladder_{env_value}")
        os.makedirs(out)
        p = subprocess.run([sys.executable, probe, repo, out], capture_output=True, text=True, timeout=120, env=env)
        return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None

    on, off = ladder_cmd("1"), ladder_cmd(None)
    check("ladder: --underpromotion with PLAZ_UNDERPROMOTION=1, not without",
          on is not None and off is not None and flag(on) == "true" and flag(off) is None)

    # ---------------------------------------------------------------- 4. conductor
    cprobe = os.path.join(tmp, "conductor_probe.py")
    with open(cprobe, "w") as f:
        f.write('''import importlib.util, json, os, sys
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("conductor", os.path.join(sys.argv[1], "conductor.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
seen = {}
def fake_run_engine(args, phase):
    seen[phase.split()[0]] = args
    return []
c.run_engine = fake_run_engine
c.run_explore(20, 4, 1, "heuristic", "")
try:
    c.run_arena(20, 4, 1, "heuristic", "", "", block=1)
except Exception:
    pass  # no engine ran: only the command line matters
import train
print(json.dumps({"explore": seen["EXPLORE"], "arena": seen.get("ARENA", []), "train": train.UNDERPROMOTION,
                  "env": os.environ.get("PLAZ_UNDERPROMOTION")}))
''')

    def conductor(**extra):
        d = tempfile.mkdtemp(dir=tmp)
        env = dict(ENV, **extra)
        p = subprocess.run([sys.executable, cprobe, repo], capture_output=True, text=True, timeout=300, env=env, cwd=d)
        if p.returncode != 0:
            return None, p.stdout + p.stderr
        return json.loads(p.stdout.strip().splitlines()[-1]), ""

    on, _ = conductor(CONDUCTOR_UNDERPROMOTION="1")
    off, _ = conductor()
    clash, text = conductor(PLAZ_UNDERPROMOTION="1")
    check("conductor: CONDUCTOR_UNDERPROMOTION=1 reaches explore, arena and training",
          on is not None and flag(on["explore"]) == "true" and flag(on["arena"]) == "true" and on["train"] is True
          and on["env"] == "1", "" if on else "probe failed")
    check("conductor: off, none of it", off is not None and flag(off["explore"]) is None and flag(off["arena"]) is None
          and off["train"] is False and off["env"] == "0")
    check("conductor: a PLAZ_UNDERPROMOTION that disagrees stops it", clash is None and "disagrees" in text)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("underpromotion uci: all passed" if not failed else f"underpromotion uci: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
