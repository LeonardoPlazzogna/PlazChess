"""Behavior test of the engine's UCI mode (--mode uci), with the heuristic
evaluator (no network, no GPU).

  1. The handshake: id, the Simulations option, uciok, readyok.
  2. "position startpos moves ..." then "go": an info line with the value
     (score cp and q) before the bestmove; "go nodes N" and a position that
     extends the game (the engine's own move included) are accepted.
  3. An illegal move and an underpromotion are refused with an info string
     and the engine goes back to the start position.
  4. Whole games: the uci-match mode plays 4 games against this engine in UCI
     mode, checking every one of its moves for legality: 4 games, no errors.

Exit code 0 = all passed. usage: python tests/test_uci_mode.py
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(repo, "engine_cpp", "build", "selfplay_engine")
UCI_ARGS = ["--mode", "uci", "--backend", "heuristic", "--n-simulations", "48",
            "--policy-temperature", "0", "--root-dirichlet-eps", "0", "--repetition-draw", "true"]
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def session(commands):
    p = subprocess.run([ENGINE] + UCI_ARGS, input="\n".join(commands + ["quit"]) + "\n",
                       capture_output=True, text=True, timeout=120)
    return [line for line in p.stdout.splitlines() if not line.startswith("[")], p.returncode


tmp = tempfile.mkdtemp(prefix="uci_mode_test_")
try:
    out, rc = session(["uci", "isready"])
    check("handshake", rc == 0 and out[:2] == ["id name PlazChess", "id author Leonardo Plazzogna"]
          and any(x.startswith("option name Simulations type spin default 48") for x in out)
          and "uciok" in out and out[-1] == "readyok", " | ".join(out))

    out, rc = session(["position startpos moves e2e4", "go nodes 32"])
    best = [x for x in out if x.startswith("bestmove")]
    info = [x for x in out if x.startswith("info depth 1 score cp ")]
    check("go: an info line with the value, then a bestmove",
          len(best) == 1 and len(info) == 1 and out.index(info[0]) < out.index(best[0])
          and " string q " in info[0] and len(best[0].split()[1]) in (4, 5), " | ".join(out))

    first = best[0].split()[1] if best else "e7e5"
    out, rc = session(["position startpos moves e2e4", "go", f"position startpos moves e2e4 {first} g1f3", "go"])
    best = [x for x in out if x.startswith("bestmove")]
    check("a position extending the game, the engine's own move included",
          len(best) == 2 and not any("illegal" in x for x in out), " | ".join(out))

    out, rc = session(["position startpos moves e2e5", "position startpos moves e2e4n", "go nodes 8"])
    refused = [x for x in out if x.startswith("info string illegal or unsupported move")]
    best = [x for x in out if x.startswith("bestmove")]
    check("an illegal move and an underpromotion refused; back to the start",
          len(refused) == 2 and "e2e5" in refused[0] and "e2e4n" in refused[1] and len(best) == 1
          and best[0].split()[1][1] == "2", " | ".join(out))

    wrapper = os.path.join(tmp, "uci_engine.sh")
    with open(wrapper, "w") as f:
        f.write("#!/bin/sh\nexec " + " ".join([ENGINE] + UCI_ARGS) + "\n")
    os.chmod(wrapper, os.stat(wrapper).st_mode | stat.S_IEXEC)
    result = os.path.join(tmp, "result.json")
    p = subprocess.run([ENGINE, "--mode", "uci-match", "--backend", "heuristic", "--uci-engine", wrapper,
                        "--uci-go", "nodes 24", "--n-games", "4", "--n-threads", "2", "--n-simulations", "24",
                        "--max-plies", "120", "--policy-temperature", "0", "--root-dirichlet-eps", "0",
                        "--result-out", result], capture_output=True, text=True, timeout=600, cwd=tmp)
    r = json.load(open(result)) if os.path.exists(result) else {}
    games = r.get("wins", 0) + r.get("draws", 0) + r.get("losses", 0)
    check("4 whole games through uci-match, every move legal", p.returncode == 0 and games == 4
          and r.get("errors") == 0, f"games {games}, errors {r.get('errors')}, terminations {r.get('terminations')}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("uci mode: all passed" if not failed else f"uci mode: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
