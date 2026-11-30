# PlazChess as a UCI engine

The engine of the long training run (LR1) as a UCI engine, for En Croissant,
Cute Chess, Arena and any other chess program that speaks UCI: the search of
`engine_cpp/`, with the network on [ONNX Runtime](https://onnxruntime.ai/)
on the processor. The packages, with the final network (cycle 1000), are in
the release `uci-c1000`.

## Files

| file | |
|---|---|
| `plazchess_uci.cpp` | the UCI front end: positions by moves or FEN, `go` with nodes, time or clock, `go infinite` and `stop`, the options below |
| `onnx_backend.cpp`, `onnx_backend.hpp` | the network on ONNX Runtime, behind the engine's backend interface |
| `check_backend.cpp`, `check_backend.py` | the network on ONNX Runtime against PyTorch's outputs on 16 positions (`models/`) |
| `half.py` | the network with its weights stored in 16 bits |
| `package.py` | the folder and the archive of a package, with the licences |
| `build.sh`, `build_linux.sh` | the builds: Windows x64 (MSYS2 UCRT64 g++) and Linux x64 |
| `portable/immintrin.h` | the BMI2 instructions of `movegen.cpp` in plain C++ |
| `VERSION` | the network the engine and the packages are named after |
| `tests/`, `results/` | the checks and measurements below, and their outputs |

## Building

ONNX Runtime 1.30.1, from its GitHub release, goes in `uci/third_party/`
(`onnxruntime-win-x64-1.30.1/`, `onnxruntime-linux-x64-1.30.1/`); the network,
`lr1-c1000-half.onnx` from the release, in `uci/models/`.

```
bash uci/build.sh             # Windows: uci/build/plazchess.exe and check_backend.exe
bash uci/build_linux.sh       # Linux:   uci/build-linux/
python uci/package.py windows # uci/dist/PlazChess-LR1-c1000-windows-x64/ and its .zip
python uci/package.py linux   # uci/dist/PlazChess-LR1-c1000-linux-x64/ and its .tar.gz
```

The program is built for x86-64-v2 (`ARCH=x86-64-v3` for AVX2 and BMI2),
with the C++ runtime linked statically. The Linux program needs glibc 2.38
or newer (Ubuntu 24.04, Debian 13, Fedora 39 or later).

```
python -B uci/half.py <LR1 code folder> <checkpoint.pt> <positions.f32> <check.bin> <out.onnx>
```

## Options

| option | default | |
|---|---|---|
| Simulations | 600 | per move when there is no clock |
| Threads | 0 | ONNX Runtime's threads; 0 lets it choose |
| MoveOverhead | 100 | milliseconds kept back for the program |
| Network | `plazchess-lr1-c1000.onnx` next to the program | the network file |
| MateSolver | on | proven mates inside the search tree, played by the shortest way |
| MovesLeft | on | among moves that clearly win or lose (\|Q\| at least 0.8), the network's moves-left head prefers the shorter win and the longer loss |

With a clock the engine shares out its time and plans to use at most a
third of what it has left, checked between waves of 32 simulations.

## Checks and measurements

The moves and results below are those of the final network (cycle 1000);
speed, clocks and memory were measured on a laptop processor (Intel i5-1340P).

- **The network on ONNX Runtime** against PyTorch (`check_backend`): largest
  difference 6.6e-4 for the 32-bit network, 9.5e-4 for the 16-bit one.
- **The 16-bit network** against the 32-bit one, with the engine's search
  (`tests/same_move_networks.py`, `results/same_move_networks.log`): the same
  move in all 200 positions taken from the network's games against Stockfish
  at cycle 1000, with `go nodes 600`. On 2,000 positions of the same games, the
  network alone (`half.py`): the same move on top in 99.9%, evaluations at most
  0.01 apart.
- **A UCI session** (`tests/uci_session.py`): uci, isready, ucinewgame,
  positions by moves and by FEN, go with nodes, movetime and clock, go twice
  without a new position, go infinite and stop, isready during a search, an
  underpromotion, quit during a search.
- **Speed** (`tests/threads.py`): about 100-120 simulations a second with
  Threads 0; 600 simulations take about 5.5 s.
- **Clocks** (`tests/clock.py`): 30 moves each at 3 min + 2 s, no clock under
  164 s; 60 plies at 1 min + 1 s with eight busy processes, lowest clock
  40.6 s.
- **A long analysis** (`tests/long_analysis.py`, `results/long_analysis_30min.log`):
  30 minutes of `go infinite`, 179,500 simulations in one tree, about 0.45 KB
  of memory a simulation, `stop` answered in 0.2 s.
- **Won endgames without tablebases** (`tests/endgames.mjs`,
  `results/endgames_wins_level*`, `_off` with the two options off): the
  endgames of the network's games against Stockfish that the Syzygy
  tablebases scored as won, 61 at Stockfish's levels 2300, 2600 and 2900,
  played twice from that position, with all the moves before it, against
  Stockfish 19 with the same settings (1 thread, 16 MB hash,
  UCI_LimitStrength at the game's level, 150,000 nodes), to mate, to the
  fifty-move rule or to ply 300.

  | | MateSolver and MovesLeft off | on |
  |---|---|---|
  | level 2300, games won on the board | 64 of 66 | 65 of 66 |
  | level 2600, games won on the board | 50 of 50 | 50 of 50 |
  | level 2900, games won on the board | 6 of 6 | 6 of 6 |
  | positions won in both runs | 59 of 61 | 60 of 61 |
  | plies to mate, median (mean) | 19.5 (23.0) | 14 (16.2) |

- **MateSolver and MovesLeft in ordinary positions**
  (`tests/same_move_options.py`, `results/same_move_options.log`): in the
  same 200 positions the move is the same with the options on and off.
- `tests/ladder_games.mjs` turns those games into the UCI moves the
  measurements use, with the chess rules of the Plaz site
  (`PLAZ_CHESS_RULES`: the path to its `public/engines/chess/engine/rules.js`).

## Licences

The code is under the repository's MIT licence. `package.py` puts in each
package the licences of ONNX Runtime (MIT, with its third-party notices), of
concurrentqueue, and of the libraries linked into the program (the GCC
runtime library exception; on Windows the MinGW-w64 runtime and winpthreads).
