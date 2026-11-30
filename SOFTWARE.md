# Hardware, software and run parameters

Everything needed to build and run the pipeline (C++ self-play, PyTorch
training, evaluation, tablebases), with the versions of the long run (LR1).
The UCI engine has its own requirements, in [`uci/README.md`](uci/README.md).

---

## 1. Hardware

| Component | Requirement | Long run |
|---|---|---|
| Processor | x86-64 with BMI2: move generation uses the PEXT instruction, and the engine does not run without it. | AMD Ryzen 9 9900X, 12 cores |
| Graphics card | NVIDIA with CUDA, for training and for self-play with the network. The first cycle, with the hand-written evaluation, needs none. | GeForce RTX 5070 Ti, 16 GB |
| Memory | The replay window is read from disk, mapped; the engine and training need a few GB. | 32 GB |
| Disk | The self-play data of the replay window, the archive of older cycles, and the tablebases (§5). | 1.4 TB, NVMe |

---

## 2. Operating system and build tools

| | Requirement | Long run |
|---|---|---|
| Operating system | Linux | Ubuntu 26.04 |
| C++ compiler | C++20 | GCC 15.2 |
| C compiler | for `-DWITH_SYZYGY=ON` (Fathom is C) | GCC 15.2 |
| CMake | 3.20 or newer | 4.2.3 |
| Threads | pthread | |
| `curl` | to download Fathom and the tablebases | |

---

## 3. CUDA, PyTorch and LibTorch

PyTorch (training) and LibTorch (inference in the engine) must be the same
version with the same CUDA build.

| | Long run |
|---|---|
| NVIDIA driver | 595.99 |
| CUDA toolkit (to build the engine) | 13.4 |
| PyTorch | 2.14.1, CUDA 13.2 build (`cu132`) |
| LibTorch | 2.14.1, `cu132` |
| cuDNN | 9.24, with PyTorch |
| Python | 3.12 |
| NumPy | 2.5 |

```bash
pip install -r requirements.txt
```

LibTorch comes from https://pytorch.org/get-started/locally/ (C++, the same
version and CUDA build); the engine finds it with
`-DCMAKE_PREFIX_PATH=/path/to/libtorch`. Without LibTorch the engine still
builds, with the hand-written and material evaluations only.

`evaluate_anchors.py`, `stockfish_ladder.py` and `data_archive.py` use the
standard library only; `conductor.py` runs the training itself, so it needs
PyTorch too. `stockfish_ladder.py` needs a Stockfish binary.

---

## 4. Third-party code

- **moodycamel ConcurrentQueue**, in `engine_cpp/third_party/concurrentqueue/`
  (header-only, its own license): the queue of the inference thread.
- **Fathom** (public domain), for Syzygy probing, only with
  `-DWITH_SYZYGY=ON`: three files (`tbprobe.c`, `tbprobe.h`, `stdendian.h`)
  downloaded into `engine_cpp/third_party/fathom/` by
  `engine_cpp/third_party/fathom/fetch_fathom.sh`.

---

## 5. Syzygy tablebases

Data files (`.rtbw` for the result, `.rtbz` for the distance to zeroing),
downloaded separately and given at run time through `SYZYGY_PATH`. The long
run used the 3-, 4- and 5-piece tables (about 1 GB).

| Set | Size | What it gives |
|---|---|---|
| 3-4-5 pieces | about 1 GB | the result and the moves of every endgame with up to five pieces |
| 6 pieces, WDL | about 68 GB | the result with six pieces |
| 6 pieces, DTZ | about 82 GB | the moves with six pieces |

- The result needs only the WDL files; the moves to learn (`SYZYGY_RESCORE`)
  need the DTZ files too.
- Download: https://tablebase.lichess.ovh/tables/standard/
- The tables are memory-mapped, so they work best on an SSD.

---

## 6. What each stage needs

| Stage | Needs |
|---|---|
| Engine, processor only | §2, ConcurrentQueue (in the repository) |
| Engine with the network | + §3 (LibTorch, CUDA) |
| Engine with the tablebases | + the C compiler, Fathom (§4) |
| Training | §3 (PyTorch, the graphics card) |
| Results and moves from the tablebases | Fathom + the tables (§5) |

---

## 7. Run parameters

The parameters live in `conductor.py` (the loop, self-play, the arena, the
measurements) and `train.py` (training); most can be set through environment
variables. The table gives the default of the code and the value of the long
run where it differs.

### Loop

| Parameter | Default | Long run |
|---|---|---|
| `CONDUCTOR_CYCLES` | 1000 | |
| `HEURISTIC_CYCLES` (constant) | 1: the first cycle plays with the hand-written evaluation | |
| `CONDUCTOR_EXPLORE_GAMES` | 1000 self-play games a cycle | 2500 |
| `CONDUCTOR_EXPLORE_CHUNK_GAMES` | 0: one block | 1250: two blocks |
| `CONDUCTOR_ARENA_GAMES` | 96 | |
| `EPOCHS` (constant), batch size | 1, 4096 | |
| `REPLAY_WINDOW_CYCLES` (constant) | 6 | |
| `CONDUCTOR_SAVE_PGN` | off | on: the games saved as `.pgn.gz` |

### Self-play search

| Parameter | Default | Long run |
|---|---|---|
| simulations a move | 400 | `CONDUCTOR_EXPLORE_SIMS_SCHEDULE=1:400,319:600,752:800` |
| `CONDUCTOR_EXPLORE_C_PUCT` | 1.5 | 1.0 |
| `CONDUCTOR_EXPLORE_PW_C` (progressive widening) | 3.0 | 1.0 |
| `CONDUCTOR_REPETITION_DRAW` (a repeated position is a draw in the search) | off | on |
| root noise (Dirichlet alpha, weight) | 0.30 → 0.10, 0.25 → 0.10 | |

### Games

| Parameter | Default | Long run |
|---|---|---|
| `CONDUCTOR_MAX_PLIES` | 200 | 300 |
| `CONDUCTOR_OPEN_POLICY_PLIES_EXPLORE` (first moves from the policy alone) | 8 | 0 |
| `CONDUCTOR_BOOK_FILE` | the built-in lines | Lichess's named openings, converted by `book_from_tsv` (3,865 lines) |
| `CONDUCTOR_BOOK_PROB` | 0.6 | 0.5 |
| `CONDUCTOR_BOOK_MIN_PLIES`, `CONDUCTOR_BOOK_PLIES` (where a game leaves the book) | -1, 12 | 2, 40 |
| resignation | value -0.90 for 8 plies, from ply 24; one game in ten without it (`CONDUCTOR_RESIGN_DISABLE_PROB`) | |

### Training

| Parameter | Default | Long run |
|---|---|---|
| `PLAZ_BLOCKS` | 10 residual blocks | 15 |
| `CONDUCTOR_UNDERPROMOTION` (the promotion head) | off | on |
| `PLAZ_VALUE_Q_WEIGHT` (share of the search's estimate in the value target) | 0.0 | 0.5 |
| `PLAZ_EMA_DECAY` (average of the weights) | 0.995 | 0.998 |
| `PLAZ_CONTEMPT` | 0.10 | 0 |
| learning rate | 1e-3, held for `CONDUCTOR_LR_HOLD_CYCLES` (15), then a cosine down to 5e-5 at `CONDUCTOR_LR_DECAY_END_CYCLE` (the last cycle) | |

### Promotion

| Parameter | Default | Long run |
|---|---|---|
| `CONDUCTOR_GATE` | `sprt`: a sequential arena | `guard`: one arena, promoted unless clearly worse |
| `CONDUCTOR_GUARD_GAMES`, `CONDUCTOR_GUARD_MIN_SCORE` | 96, 0.45 | |
| `CONDUCTOR_PROMOTE_WARMUP_CYCLES` | 15 | |
| `CONDUCTOR_ARENA_TEMPERATURE` (0: the best move) | 1.0 | 0 |
| `CONDUCTOR_ARENA_C_PUCT`, `CONDUCTOR_ARENA_PW_C`, `CONDUCTOR_ARENA_MAX_DEPTH` | 1.1, 3.0, 48 | 1.0, 1.0, 64 |

### Measurements against Stockfish

| Parameter | Default | Long run |
|---|---|---|
| `CONDUCTOR_LADDER_SCHEDULE` | none | `10:50,20:150,30:300,50`: every 10 cycles up to 50, every 20 up to 150, every 30 up to 300, then every 50 |
| `CONDUCTOR_LADDER_LEVELS` | 1400, 1700, 2000, 2300, 2600, 2900, 3190 | |
| `CONDUCTOR_LADDER_NEAREST` | 0: every level | 4: the four nearest the last result |
| `CONDUCTOR_LADDER_GAMES` | 100 per level | |

### Tablebases

| Parameter | Default | Long run |
|---|---|---|
| `SYZYGY_PATH` | none | the 3-4-5 tables |
| `SYZYGY_RESCORE` (the moves to learn from the DTZ tables) | off | on |
| `SYZYGY_RESCORE_PLIES` (endgame samples per game) | 8 | |

### Compute

The long run took 734.7 hours over 32.2 days for its 1000 cycles, about 44
minutes a cycle. `bench selfplay` (`engine_cpp/tools/bench.cpp`) measures the
games per hour of a machine.

The run writes `run_state.json` and phase markers, so that it starts again
from the right cycle and phase after an interruption, a timestamped log, and
`cycle_summary.csv`.
