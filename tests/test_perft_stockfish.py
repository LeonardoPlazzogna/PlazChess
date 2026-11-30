"""Move generation against Stockfish: perft move by move ("go perft"), with
--underpromotion, on the Chess Programming Wiki's standard positions (castling,
en passant, promotions, checks) and on positions full of promotions for both
colors; every root move's count and the total must be identical. Without the
option the engine's root moves must be Stockfish's minus the underpromotions
(promotions to a queen only).

Skipped (exit 0, and it says so) when Stockfish is not found
($PLAZ_STOCKFISH or ~/stockfish/sf_19). usage: python tests/test_perft_stockfish.py
"""
import os
import re
import subprocess
import sys

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERFT = os.path.join(repo, "engine_cpp", "build", "perft")
# Stockfish: $PLAZ_STOCKFISH, or "stockfish" found on the PATH
STOCKFISH = os.environ.get("PLAZ_STOCKFISH", "stockfish")
POSITIONS = [  # (FEN, depth)
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3),
    ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 3),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3),
    ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", 4),
    ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", 4),
    ("r3k2r/1P6/8/8/8/8/1p6/R3K2R w KQkq - 0 1", 3),
    ("r3k2r/1P6/8/8/8/8/1p6/R3K2R b KQkq - 0 1", 3),
    ("7k/5P2/6K1/8/8/8/8/8 w - - 0 1", 5),
    ("8/6P1/8/8/8/8/1p6/K1k5 w - - 0 1", 5),
]
LINE = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?): (\d+)$")
failed = []


def check(name, ok, detail=""):
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        failed.append(name)


def divide(text):
    moves = {m[1]: int(m[2]) for m in map(LINE.match, text.splitlines()) if m}
    total = re.search(r"Nodes searched: (\d+)", text)
    return moves, int(total[1]) if total else None


def engine_perft(fen, depth, under):
    args = [PERFT, "--fen", fen, "--depth", str(depth), "--divide"] + (["--underpromotion"] if under else [])
    return divide(subprocess.run(args, capture_output=True, text=True, timeout=600).stdout)


def stockfish(fen, depth):
    p = subprocess.run([STOCKFISH], input=f"uci\nposition fen {fen}\ngo perft {depth}\nquit\n",
                       capture_output=True, text=True, timeout=600)
    return divide(p.stdout)


if not os.path.exists(STOCKFISH):
    print(f"perft vs Stockfish: skipped, no Stockfish at {STOCKFISH}")
    sys.exit(0)

for fen, depth in POSITIONS:
    sf_moves, sf_total = stockfish(fen, depth)
    on_moves, on_total = engine_perft(fen, depth, True)
    wrong = sorted(set(sf_moves) ^ set(on_moves)) + sorted(m for m in sf_moves if on_moves.get(m) not in (None, sf_moves[m]))
    check(f"perft {depth} with underpromotions: {fen}", sf_total is not None and on_total == sf_total and not wrong,
          f"Stockfish {sf_total}, engine {on_total}" + (f", differing moves {wrong[:6]}" if wrong else ""))
    off_moves, _ = engine_perft(fen, depth, False)
    queen_only = {m for m in sf_moves if len(m) == 4 or m[4] == "q"}
    check(f"root moves without the option: Stockfish's minus underpromotions: {fen}", set(off_moves) == queen_only,
          f"{len(off_moves)} moves, {len(sf_moves) - len(queen_only)} underpromotions left out")

print("perft vs Stockfish: all passed" if not failed else f"perft vs Stockfish: {len(failed)} FAILED")
sys.exit(1 if failed else 0)
