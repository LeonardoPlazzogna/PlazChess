# PlazChess

[![selfchecks](https://github.com/LeonardoPlazzogna/PlazChess/actions/workflows/selfchecks.yml/badge.svg)](https://github.com/LeonardoPlazzogna/PlazChess/actions/workflows/selfchecks.yml)

A self-play chess engine in the AlphaZero/LeelaChessZero style, developed as
a Bachelor's thesis project. The goal is to train a chess-playing agent from
zero human game knowledge — no opening books beyond a small set of seed
lines, no hand-crafted evaluation beyond an initial bootstrap phase — purely
through repeated self-play guided by Monte Carlo Tree Search and a neural
network that learns to predict both move policy and position value from the
games it generates itself.

The project combines an **MCTS search engine in C++** (bitboard move
generation with PEXT, LibTorch inference, multithreaded self-play) with a
**PyTorch** training loop (a residual policy-value network with
Squeeze-and-Excitation blocks and a WDL head), orchestrated by a Python
script that repeats the **EXPLORE → TRAIN → ARENA** cycle: self-play games
generate training data, the network is trained on a windowed replay buffer,
and the resulting candidate is gated against the current champion before
being promoted. Progress is also tracked against a set of fixed-strength
anchors (rather than only self-referential arena results), and endgame
positions can be adjudicated and rescored exactly using Syzygy tablebases.

The C++ engine exists because the training loop's throughput is bound by how
many self-play games can be generated per hour: an early pure-Python/C
prototype was rewritten from the ground up in C++20 to get bitboard move
generation, a proper MCTS implementation with batched GPU inference, and
lock-free multithreading, all validated against the original at each stage of
the rewrite via structural self-checks and, where a real network is
available, numerical parity checks against the PyTorch reference. The engine
also runs natively on both Linux and Windows.

Everything here is implemented from scratch — move generation, search,
feature encoding, dataset serialization, the training loop and the
orchestration around them — with no chess library and no ready-made
AlphaZero/RL framework underneath; PyTorch and LibTorch serve only as the
tensor and inference layer. The only third-party code in the repository is
moodycamel's ConcurrentQueue and, optionally, Fathom for Syzygy probing,
both vendored under `engine_cpp/third_party/` and kept under their own
licenses.

## Status

This repository is architecturally complete and validated at the structural
level — bitboard move generation matches a reference via perft, and the
C++ self-play/MCTS/training pipeline is checked at each stage of its
rewrite against the PyTorch prototype it replaced. It has not, however,
been trained to real playing strength, and the obstacle is throughput
rather than capability. The loop is sized at 1000 cycles of 1000 self-play
games — on the order of a million games, each move of each game costing
several hundred network evaluations. On a single RTX 4090, the hardware
this budget was designed around (see
[`SOFTWARE.md`](SOFTWARE.md#10-run-parameters-default-values)), the full run
is estimated at about **102 days** of continuous compute. That is the actual
constraint: not that the code needs a GPU to run — it runs without one — but
that a complete run is a three-month unattended job even on the intended
hardware, and an order of magnitude beyond that without it. The figure comes
from `bench selfplay`, which measures games/hour on whatever machine it is
given and extrapolates the run duration, so it can be reproduced rather than
taken on trust. Hence no chess-specific self-play results yet.

That single constraint is what decides where the work stops, and it
accounts for the remaining gaps directly. The LibTorch inference path and
the Syzygy probe are written and reviewed but have never run against a real
GPU or real tablebases — `preflight.sh` exists precisely to validate them on
the machine that has both. And there is no interface for playing against the
engine, no UCI support and no "give me a move for this position" mode: not
because it would be hard to add on top of what is already here, but because
an untrained network offers nothing worth playing against, so every entry
point built so far serves the training loop instead.

The same self-play/MCTS/policy-value methodology this engine implements was
trained to completion on a structurally different game — Italian draughts,
in [PlazDraughts](https://github.com/LeonardoPlazzogna/PlazDraughts) —
where it ran for real and was measured against fixed-depth alpha-beta
opponents, against its own frozen generations and against an external engine.
The network did learn from self-play alone: within 40–60 cycles it won almost
every game against alpha-beta up to depth 8, and a 200-cycle run beat a
100-cycle one by +67 Elo [+18, +119]. The gains also flattened early — against
its own past generations, progress stayed detectable only up to about cycle
40–50 of the 100-cycle run — and against a deliberately weakened Kingsrow
Italian it never won a game in either run: 27 draws in 50 for the 100-cycle
champion, 30 for the 200-cycle one, losses for the rest. That project is the
empirical evidence that the approach implemented here learns, together with a
measured record of where it stops; this repository is the harder, GPU-bound
instance of the same idea, built and ready to run once that hardware is
available.

The accompanying Bachelor's thesis — *The Algorithmic Emergence of Strategic
Reasoning: An End-to-End Deep Reinforcement Learning Approach to Chess and
Italian Draughts* (Politecnico di Milano, Mathematical Engineering, defense
scheduled for 2026) — studies this repository as its primary implementation,
and discusses the port to Italian draughts as a generality case study.
Citation metadata is in [`CITATION.cff`](CITATION.cff).

## Architecture

- **`engine_cpp/`** — C++20 engine: bitboard move generation (requires a CPU
  with BMI2), MCTS search (PUCT, progressive widening, virtual loss,
  transposition table), LibTorch inference, multithreaded self-play/arena,
  feature encoder, Syzygy tablebase probing (via
  [Fathom](engine_cpp/third_party/fathom), vendored separately). Main
  executable: `selfplay_engine` (see `src/main.cpp`); other targets under
  `tools/` for tests, benchmarks and parity checks.
- **`model.py`** — convolutional policy-value network (residual blocks + SE),
  WDL (win/draw/loss) value head.
- **`train.py`** — PyTorch training loop over self-play data (`.npz`).
- **`conductor.py`** — orchestrator: invokes `selfplay_engine` (explore/arena
  phases) and `train.py` for each cycle, handles gating/promotion of the
  champion model, windowed replay buffer, resume after interruption.
- **`evaluate_anchors.py`** — measures the candidate model's absolute ELO
  strength against a set of fixed-strength anchors (the conductor's arena is
  self-referential and isn't enough on its own).
- **`calibrate_search.py`** — calibrates search hyperparameters (`c_puct`,
  `n_simulations`, temperature) at fixed weights.
- **`preflight.sh` / `preflight.ps1`** — end-to-end pre-run validation
  (build, selfcheck, C++/PyTorch parity check, Syzygy probe, benchmark,
  conductor dry-run) for Linux/Windows respectively.
- **`run_validation.sh`** — build + parity check + NPS benchmark, with a
  smoke test of the anchored evaluation.
- **`build.ps1`** — native Windows build (MSVC + LibTorch).
- **`SOFTWARE.md`** — complete list of hardware/dependencies/toolchain
  required for each stage of the pipeline (build, training, self-play,
  tablebases).

## Quick requirements

- x86-64 CPU with **BMI2** (mandatory: move generation uses the PEXT
  instruction).
- CUDA-capable NVIDIA GPU for training/inference (the initial "heuristic"
  cycle also runs on CPU only).
- CMake ≥ 3.20, C++20 compiler (GCC/Clang on Linux, MSVC on Windows).
- Python 3.11 + PyTorch, LibTorch (same version/CUDA tag as PyTorch).

Full list, exact versions and installation instructions in
[`SOFTWARE.md`](SOFTWARE.md). For the Python environment:
`pip install -r requirements.txt` (installs PyTorch cu130 + NumPy).

## Build

**Linux**
```bash
cmake -B engine_cpp/build -S engine_cpp \
      -DWITH_LIBTORCH=ON -DWITH_SYZYGY=OFF -DWITH_INFER_OPT=ON \
      -DCMAKE_PREFIX_PATH=/path/to/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build engine_cpp/build -j
```
or, for a full pre-run validation:
```bash
export LIBTORCH=/path/to/libtorch
./preflight.sh
```

**Windows**
```powershell
$env:LIBTORCH = "C:\path\libtorch"
.\build.ps1
# full pre-run validation:
.\preflight.ps1
```

## Validation

Most of the checks behind the claims in [Status](#status) need neither a GPU
nor LibTorch: they build and run on any machine with a C++20 toolchain, so
the correctness of the engine can be reproduced without the hardware the
training itself requires.

```bash
cmake -B engine_cpp/build -S engine_cpp -DCMAKE_BUILD_TYPE=Release
cmake --build engine_cpp/build -j
```

Each of the following targets is then a standalone executable in
`engine_cpp/build/`, printing a per-test report and exiting non-zero if any
check fails. All six also run in CI on every push — the badge at the top of
this page reports their current state.

| Target | What it verifies |
|---|---|
| `perft` | Move generation against the standard perft counts for the starting position (depth 1–6: 20, 400, 8902, 197281, 4865609, 119060324). Takes the max depth as an argument, default 5. |
| `mcts_selfcheck` | Structural correctness of the search: determinism at a fixed seed, legality of every chosen move, non-negative search entropy, root policy normalization (sums to 1 at tau=1, one-hot at tau=0). |
| `inference_engine_selfcheck` | The riskiest part of the rewrite — the inference thread's lock-free submission queue and the per-request wakeup handshake — under multithreaded stress, asserting every reply is a finite value and a normalized distribution; then the full production topology of N workers sharing a single engine. Both against a mock backend, so no GPU is needed. |
| `selfplay_selfcheck` | Full self-play games with opening book, resign and quickdraw enabled, asserting the sub-sampling cap, Z within range, PF normalized to 1 and every PD row normalized to 1 (the per-row target the training loss assumes), then writing a real `.npz`. |
| `syzygy_selfcheck` | The tablebase logic that doesn't need the tables themselves: piece count, probe shape, WDL→winner mapping, adjudication fallback. |
| `tree_reset_regression` | Regression guard for a stale-MCTS-tree bug: replays every move of every game on an independent position and checks it was legal when chosen. |

Two further checks do require the full stack. `parity_check_libtorch` (built
only with `-DWITH_LIBTORCH=ON`) compares the C++ inference output against
PyTorch on the same traced model and input — see
`tools/gen_parity_check_model.py` — and `syzygy_probe` (only with
`-DWITH_SYZYGY=ON`) probes real tablebases on known endgames. Both are
chained, together with the throughput benchmark, by `preflight.sh` /
`preflight.ps1`, which end with a conductor dry-run and a resume test — on
Windows those last two are opt-in (`-FullDryRun`), since they run real
training, and the Windows script instead adds a self-play diagnostic on the
production path.

## Running

```bash
python conductor.py
```
Main parameters can be overridden via environment variables (e.g.
`CONDUCTOR_CYCLES`, `CONDUCTOR_EXPLORE_GAMES`, `CONDUCTOR_ARENA_GAMES`,
`SYZYGY_PATH`) — default values and meaning in
[`SOFTWARE.md`](SOFTWARE.md#10-run-parameters-default-values).

The run writes progress/logs to `saved_games_pgn/` and checkpoints to
`weights/` (both generated at runtime, not versioned) and automatically
resumes from the last completed cycle after an interruption. Setting
`CONDUCTOR_SAVE_PGN=1` also exports the games played to `.pgn` there, which
is off by default since training only consumes the `.npz`.

## License

Own code released under the [MIT](LICENSE) license. Vendored libraries in
`engine_cpp/third_party/` (moodycamel ConcurrentQueue, Fathom) keep their
original licenses.
