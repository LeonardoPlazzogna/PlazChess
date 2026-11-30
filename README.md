# PlazChess

[![selfchecks](https://github.com/LeonardoPlazzogna/PlazChess/actions/workflows/selfchecks.yml/badge.svg)](https://github.com/LeonardoPlazzogna/PlazChess/actions/workflows/selfchecks.yml)

A chess engine that learned from its own games, in the AlphaZero style: a
C++20 engine (bitboard move generation, Monte Carlo tree search,
multithreaded self-play, LibTorch inference) and a PyTorch policy-value
network, trained in a loop of three phases. The champion network plays games
against itself (EXPLORE), a candidate learns from them (TRAIN), and the
candidate takes the champion's place only if it holds up in a match against it
(ARENA). Move generation, search, feature encoding, the dataset, the training
loop and the orchestration are written from scratch, with no chess library
and no reinforcement-learning framework; PyTorch and LibTorch are the tensor
and inference layer.

The network was trained in one long run (LR1) of 1000 cycles, from 26 October
to 27 November 2026, on one graphics card: 2.5 million games against itself,
192 million positions to learn from, 735 hours of computing. It starts from
the rules: the first cycle is played with a hand-written evaluation, every
later one with the network. Half of the games begin with a line of Lichess's
catalogue of named openings (3,865 lines, public domain), left at a random
half-move between the 2nd and the 40th; the others begin from the starting
position.

A UCI engine built on the final network (cycle 1000) plays in En Croissant,
Cute Chess, Arena and any other UCI program: see [`uci/`](uci/README.md) and
the release [`uci-c1000`](https://github.com/LeonardoPlazzogna/PlazChess/releases/tag/uci-c1000).
The same network plays in the browser on the
[Plaz site](https://leonardoplazzogna.github.io/chess/play/), whose
[How it learned](https://leonardoplazzogna.github.io/chess/how-it-learned/)
page follows the long run cycle by cycle; the file it loads is on
[Hugging Face](https://huggingface.co/LeonardoPlazzogna/PlazChess).

## Results

The final network, with the search it was measured with (600 simulations a
move, its best move), against Stockfish held back to fixed levels
(`UCI_LimitStrength`; 1 thread, 16 MB of hash, 150,000 nodes a move): 100
games per level, from openings of a book cut at 8 half-moves, each played with
both colours.

| Stockfish level | won | drawn | lost |
|---|---|---|---|
| 2300 | 85 | 2 | 13 |
| 2600 | 50 | 13 | 37 |
| 2900 | 3 | 30 | 67 |
| 3190 | 0 | 18 | 82 |

The level it scores half the points against is 2652 (95% interval
2606–2698). Measured along the run, it went from level 1572 at cycle 10 to
2254 at cycle 30 and 2361 at cycle 300, and reached 2646 at cycle 800; from
there to the end it held still.

The same network with more or fewer simulations a move, against the same
levels:

| simulations a move | 2 | 100 | 300 | 600 | 1600 | 6000 |
|---|---|---|---|---|---|---|
| Stockfish level | 1777 | 2384 | 2571 | 2652 | 2766 | 2777 |

Against Stockfish at full strength (no level limit, 150,000 nodes a move) it
won none of 100 games: 1 draw at 600 simulations, 2 at 6000. Against its own
champions of cycles 800, 850, 900 and 950 it is level: 548 won, 519 drawn and
533 lost in 1,600 games.

`stockfish_ladder.py` runs these measurements; during the run the conductor
calls it every 10 to 50 cycles and writes the results to
`saved_games_pgn/ladder.csv`.

## Method

- **Self-play.** 2,500 games a cycle, by the champion with Monte Carlo tree
  search (PUCT with progressive widening, a transposition table, batched
  inference on the graphics card): 400 simulations a move, 600 from cycle 319,
  800 from cycle 752. A position repeated inside the search counts as a draw.
  A game ends by mate, stalemate, the fifty-move rule or threefold repetition,
  by resignation when the search's value stays at -0.9 or below for 8
  half-moves after the 24th, or at 300 half-moves; one game in ten is played
  to the end, to measure how often a resignation would have been wrong. With
  five pieces or fewer the Syzygy tablebases give the result, and the moves
  to learn.
- **Training.** The candidate learns from the last six cycles of games: the
  search's visits as the policy target, and as the value target half the
  game's result and half the search's estimate of the position. The network
  that plays is an average of the weights over the last steps (decay 0.998).
  The learning rate stays at 1e-3 for 15 cycles, then follows a cosine down
  to 5e-5 at cycle 1000.
- **Promotion.** The candidate plays 96 games against the champion, both
  playing their best move, and takes its place if it scores at least 45% of
  the points.
- **The network.** A residual network of 15 blocks with
  squeeze-and-excitation, 18.3 million parameters. Its input is 105 planes of
  8×8: the position and the seven before it, from the side to move's point of
  view. It gives a move as a from-square and a to-square, with a small head for
  the piece a promoting pawn becomes; the chances of winning, drawing and
  losing; and the number of half-moves left.

## Repository

- **`engine_cpp/`**: the C++20 engine: bitboard move generation (it needs a
  processor with BMI2), Monte Carlo tree search, the feature encoder,
  LibTorch inference, multithreaded self-play and arena, Syzygy probing
  through Fathom, a UCI mode and matches against UCI engines. Main program:
  `selfplay_engine` (`src/main.cpp`); checks, benchmarks and tools in `tools/`,
  among them `book_from_tsv`, which turns Lichess's opening files into the
  engine's book.
- **`model.py`**: the policy-value network.
- **`train.py`**: training on the self-play data (`.npz`).
- **`conductor.py`**: the run: self-play, training and arena for each cycle,
  the replay window, the promotion of candidates, the Stockfish measurements,
  and the restart from where an interrupted run stopped.
- **`stockfish_ladder.py`**: a network's level on Stockfish's scale.
- **`value_check.py`**: each cycle, whether the value head judges new
  positions or remembers the games it learned from.
- **`data_archive.py`**: the archive of the data leaving the replay window.
- **`evaluate_anchors.py`**, **`calibrate_search.py`**: the candidate against
  fixed opponents, and the search's settings measured at fixed weights.
- **`tools_run_report.py`**: a report of a run folder: learning, game endings
  and timings.
- **`preflight.sh`**, **`run_validation.sh`**: the checks before a run, on the
  machine with the graphics card.
- **`uci/`**: the UCI engine: the search with the network on ONNX Runtime on
  the processor, its builds and packages for Windows and Linux, and its
  measurements ([`uci/README.md`](uci/README.md)).
- **`tests/`**: the Python tests of the conductor, the training and the
  ladder.
- **[`SOFTWARE.md`](SOFTWARE.md)**: hardware, software and versions, and the
  run's parameters.

## Requirements

- An x86-64 processor with BMI2 (move generation uses PEXT).
- Linux and an NVIDIA graphics card with CUDA for training and for self-play
  with the network; the engine also builds and runs without them, on its
  hand-written evaluation.
- CMake 3.20 or newer and a C++20 compiler; Python with PyTorch, and LibTorch
  of the same version and CUDA build.

The versions of the long run and the installation are in
[`SOFTWARE.md`](SOFTWARE.md); for Python, `pip install -r requirements.txt`.

## Build

```bash
cmake -B engine_cpp/build -S engine_cpp \
      -DWITH_LIBTORCH=ON -DWITH_SYZYGY=ON -DWITH_INFER_OPT=ON \
      -DCMAKE_PREFIX_PATH=/path/to/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build engine_cpp/build -j
```

`-DWITH_SYZYGY=ON` needs Fathom in `engine_cpp/third_party/fathom/`
(`fetch_fathom.sh` there downloads it). The checks before a run, with the
build, the parity of LibTorch against PyTorch, the tablebases and a short
trial of the conductor:

```bash
export LIBTORCH=/path/to/libtorch
./preflight.sh
```

## Validation

Most checks need neither a graphics card nor LibTorch:

```bash
cmake -B engine_cpp/build -S engine_cpp -DCMAKE_BUILD_TYPE=Release
cmake --build engine_cpp/build -j
```

Each of these programs in `engine_cpp/build/` prints its report and exits
with an error if a check fails. All eight run in the `selfchecks` workflow on
every push, whose state is the badge at the top of this page.

| Program | What it checks |
|---|---|
| `perft` | Move generation against the standard perft counts from the starting position (depth 1–6: 20, 400, 8902, 197281, 4865609, 119060324); the depth is the argument, 5 by default. |
| `mcts_selfcheck` | The search: the same moves at a fixed seed, every chosen move legal, a non-negative search entropy, the root policy summing to 1 at temperature 1 and one-hot at temperature 0. |
| `search_sign_check` | The side to move prefers its own good moves: the search takes a queen given away. |
| `inference_engine_selfcheck` | The inference thread's lock-free queue and the wake-up of each request, under multithreaded stress, with every reply finite and normalised; then N workers sharing one engine. Against a mock network, with no graphics card. |
| `selfplay_selfcheck` | Whole self-play games with the opening book, resignation and quick draws: the cap on samples per game, the result targets in range, every policy target summing to 1; then a real `.npz`. |
| `syzygy_selfcheck` | The tablebase logic that does not need the tables: piece count, probe shape, the result as a winner, the fallback when a probe fails. |
| `tree_reset_regression` | Every move of every game replayed on an independent position: it was legal when chosen. |
| `behavior_checks` | The canonical frame, the training targets against inference, the labels, the arena and the opening book. |

Two more checks need the full stack: `parity_check_libtorch` (with
`-DWITH_LIBTORCH=ON`) compares the C++ inference with PyTorch on the same model
and input (`tools/gen_parity_check_model.py`), and `syzygy_probe` (with
`-DWITH_SYZYGY=ON`) probes real tablebases on known endgames. `preflight.sh`
runs them with the benchmark, a short trial of the conductor and a restart.

The Python tests are programs of their own: `python tests/test_gate_guard.py`
and the like, each exiting with 0 when it passes. Some need Linux.

## Running

```bash
python conductor.py
```

The settings are environment variables read by `conductor.py` and
`train.py`; their defaults, and the values of the long run, are in
[`SOFTWARE.md`](SOFTWARE.md#7-run-parameters). The run writes its records to
`saved_games_pgn/` and its checkpoints to `weights/`, and after an interruption
starts again from the last completed cycle. `CONDUCTOR_SAVE_PGN=1` also saves
the games played, as `.pgn`.

## Italian draughts

The same method, on Italian draughts, is
[PlazDraughts](https://github.com/LeonardoPlazzogna/PlazDraughts), which also
plays on the [Plaz site](https://leonardoplazzogna.github.io/draughts/play/): two runs of 100 and 200 cycles
on one graphics card. Against fixed-depth alpha-beta
opponents up to depth 8 it took between 87% and 100% of the points within
20 cycles; the 200-cycle champion beat the 100-cycle one 36 to 17, with 47
draws; against a deliberately weakened Kingsrow Italian it never won, and
drew 27 and 30 games out of 50.

## Thesis

The Bachelor's thesis *The Algorithmic Emergence of Strategic Reasoning: An
End-to-End Deep Reinforcement Learning Approach to Chess and Italian Draughts*
(Politecnico di Milano, Mathematical Engineering, 2026) describes this engine
and the port to Italian draughts; it was written before the long run, so its
results are not in it. The PDF is in
[PlazDraughts](https://github.com/LeonardoPlazzogna/PlazDraughts/blob/main/docs/thesis.pdf).
Citation metadata is in [`CITATION.cff`](CITATION.cff).

## License

The code and the networks are released under the [MIT](LICENSE) license.
Third-party parts keep their own licenses: moodycamel's ConcurrentQueue
(`engine_cpp/third_party/concurrentqueue/`), Fathom (downloaded into
`engine_cpp/third_party/fathom/`, public domain), ONNX Runtime (MIT, in the
UCI packages) and Lichess's opening catalogue (CC0). The Syzygy tablebases
are not included.
