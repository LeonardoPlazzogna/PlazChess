# Software required to run the pipeline

COMPLETE list of all software/dependencies needed to build and run the
engine (C++ self-play + PyTorch training + evaluation + tablebases),
including **Fathom** and the **Syzygy tablebases** used for endgame
adjudication and rescoring.

Legend: **[TRAIN]** needed for Python training · **[C++]** needed for the C++
engine · **[GPU]** requires the GPU · **[TB]** needed only for Syzygy
tablebases · **[opt]** optional.

---

## 1. Hardware

| Component | Requirement | Notes |
|---|---|---|
| CPU | x86-64 **with BMI2 (PEXT instruction)** | MANDATORY: the bitboard move generator uses PEXT. The engine does not work on a CPU without BMI2. |
| GPU | NVIDIA CUDA-capable (target: RTX 4090, Ada) | Needed for training and LibTorch inference. Cycle 1 "heuristic" also runs without a GPU. |
| RAM | ~64 GB recommended | Replay buffer + training batches. |
| Disk | see §7 | +~1 GB (Syzygy 5) up to ~150 GB (Syzygy 6 WDL+DTZ). |

---

## 2. Operating system and build toolchain **[C++]**

- **Linux** (training/production machine).
- **Windows** — native run supported: see **§11** (PowerShell tooling + MSVC toolchain).
- **CMake ≥ 3.20** (`CMakeLists.txt`).
- **C++20 compiler** (GCC ≥ 11 or a recent Clang).
- **C compiler** — REQUIRED when building with `-DWITH_SYZYGY=ON` (Fathom's
  `tbprobe.c` is C; CMake runs `enable_language(C)`).
- **pthread / Threads** (`find_package(Threads)`) — inference thread, workers,
  and Fathom's internal locking.
- `curl` — to download Fathom and the tables.

---

## 3. NVIDIA GPU stack **[GPU]**

- **NVIDIA driver** compatible with the CUDA version in use.
- **CUDA Toolkit 13.0** (tag `cu130`, consistent with PyTorch/LibTorch below).
- **cuDNN** (required by PyTorch/LibTorch for convolutions).

> Golden rule: **a single CUDA version** shared between PyTorch (training) and
> LibTorch (C++ inference), same `cu130` tag, to avoid driver/runtime mismatches.

---

## 4. Python environment (training + orchestration) **[TRAIN]**

- **Python 3.11**
- **PyTorch 2.9.1 + cu130** (`torch`, CUDA build) — used by `train.py`,
  `model.py`.
- **NumPy** — `.npz` dataset, replay buffer.
- Standard library only: `conductor.py`, `evaluate_anchors.py` (no extra
  dependency: subprocess/json/csv/logging/argparse).

Typical installation (adjust the CUDA tag to the actual machine):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install numpy
```

---

## 5. LibTorch — C++ inference **[C++][GPU]**

- **LibTorch 2.9.1 (cu130)**, SAME version and CUDA tag as PyTorch.
- Downloadable from https://pytorch.org/get-started/locally/ (select
  "LibTorch", C++, the correct version and CUDA tag).
- Enabled with `-DWITH_LIBTORCH=ON -DCMAKE_PREFIX_PATH=/path/to/libtorch`.
- Without LibTorch the engine still compiles, but only the `heuristic` /
  `material` backends (useful for cycle 1 and for tests, not for the network).

---

## 6. Third-party libraries

### 6.1 moodycamel ConcurrentQueue **[C++]** — already present
- Lock-free MPSC queue for the inference thread.
- **Vendored** in `engine_cpp/third_party/concurrentqueue/` (header-only,
  no action required).

### 6.2 Fathom (Syzygy probing) **[C++][TB]** — TO DOWNLOAD
- Library to probe Syzygy tablebases (jdart1/Fathom, **public domain**).
- **Not included in the repo**: 3 files (`tbprobe.c`, `tbprobe.h`,
  `stdendian.h`) to place in `engine_cpp/third_party/fathom/`.
- Download with the provided script (requires network + `curl`):
  ```bash
  ./engine_cpp/third_party/fathom/fetch_fathom.sh
  ```
- Needed ONLY when building with `-DWITH_SYZYGY=ON`. Requires the C compiler
  and pthread (§2).
- Details: `engine_cpp/third_party/fathom/README.md`.

---

## 7. External data — Syzygy tablebases **[TB]** — TO DOWNLOAD

These are DATA FILES (`.rtbw` = WDL, `.rtbz` = DTZ), not code. Downloaded
separately and passed at runtime via `--syzygy-path` (or env `SYZYGY_PATH`).

| Set | Size | What it enables |
|---|---|---|
| 3-4-5 men | **~1 GB** (WDL+DTZ) | Full pipeline validation (start here). |
| 6 men — **WDL** | **~68 GB** | Adjudication (Part 1): exact endgame outcome. |
| 6 men — **DTZ** | **~82 GB** (total ~150 GB) | Policy rescoring (Part 2): optimal moves. |
| 7 men | ~18 TB | Out of scope, not used. |

- **Part 1 (adjudication)** requires only the **WDL** files (`.rtbw`).
- **Part 2 (DTZ rescoring)** ALSO requires the **DTZ** files (`.rtbz`).
- Download mirror: https://tablebase.lichess.ovh/tables/standard/
- Recommendation: keep the tables on **SSD** (probes are random reads; they
  slow down on HDD).
- Memory: accessed via `mmap`, NOT loaded into RAM — the RAM actually used
  is only the working set of probed pages.

Enabling it in the pipeline (environment variables read by `conductor.py`):
```bash
export SYZYGY_PATH=/path/to/tables      # enables adjudication (Part 1)
export SYZYGY_RESCORE=1                 # enables DTZ rescoring (Part 2, needs DTZ)
export SYZYGY_RESCORE_PLIES=8           # endgame samples per game
```

---

## 8. What's needed for WHAT (summary by stage)

| Stage | Needs |
|---|---|
| Build engine (CPU only) | §2 (C++ toolchain), moodycamel (already present) |
| Build engine + network | + §5 (LibTorch), §3 (CUDA/cuDNN) |
| Build engine + tablebases | + §2 (C compiler), §6.2 (Fathom) — `-DWITH_SYZYGY=ON` |
| Training | §4 (Python+PyTorch), §3 (GPU) |
| Self-play / arena with network | §5 (LibTorch), §3 (GPU) |
| Endgame adjudication (P1) | §6.2 (Fathom) + §7 **WDL** tables |
| Policy rescoring (P2) | §6.2 (Fathom) + §7 **WDL+DTZ** tables |

---

## 9. Note — DEVELOPMENT machine (not representative)

The development environment (Windows/MSYS2/MinGW GCC, **without
GPU/LibTorch/CUDA**, without Fathom/tables) can only build and run the CPU
paths: chess engine, MCTS, `heuristic`/`material` backends, encoder, and the
Syzygy stubs (`WITH_SYZYGY=OFF`). Convergent training, LibTorch/GPU inference
and REAL Syzygy probing are only validated on the target machine (see
`run_validation.sh`, which includes the Syzygy section: `WITH_SYZYGY=ON`
build + `syzygy_probe` + explore with rescoring).

---

## 10. Run parameters (default values)

Parameters live in **`conductor.py`** (loop / self-play / gating / schedule)
and **`train.py`** (training) — those remain the source of truth; here are
the current values, **tuned for a single RTX 4090**. Many can be overridden
via env.

### Loop and budget
| Parameter | Value | Meaning |
|---|---|---|
| `CYCLES` | 1000 | total cycles |
| `HEURISTIC_CYCLES` | 1 | initial cycles with the heuristic backend (before the network) |
| `EXPLORE_GAMES` | 1000 | self-play games per cycle (training **data**) |
| `ARENA_GAMES` | 96 | arena games per cycle (gating, ~10% overhead) |
| `EPOCHS` | 1 | training epochs per cycle (over the replay window) |
| `batch_size` | 4096 | set in conductor.py, passed to train.py |

### MCTS (SearchConfig, per phase)
| Parameter | Explore | Arena |
|---|---|---|
| `n_simulations` | 400 | 600 |
| `c_puct` | 1.5 | 1.1 |
| `root_dirichlet_alpha` | 0.30 → 0.10 (scheduled) | 0.08 |
| `root_dirichlet_eps` | 0.25 → 0.10 | 0.0 |

### Training — long-run optimizations
| Parameter | Value | Meaning |
|---|---|---|
| `REPLAY_WINDOW_CYCLES` | 6 | training reviews the last K cycles of data |
| `PRUNE_OLD_DATA` | True | deletes data outside the window (disk bound) |
| `LR_BASE` / `LR_FLOOR` | 1e-3 / 5e-5 | initial / minimum learning rate |
| `LR_HOLD_CYCLES` / `LR_DECAY_END_CYCLE` | 40 / 400 | hold, then cosine decay |
| `CONTEMPT` | 0.10 | (train.py) contempt in the WDL value |

### Gating (CHAMPION model)
| Parameter | Value | Meaning |
|---|---|---|
| `PROMOTE_WARMUP_CYCLES` | 15 | always promotes during warmup (noisy SPRT) |
| `PROMOTE_MIN_SCORE` | 0.53 | arena win-rate threshold to promote after warmup |
| `BEST_WEIGHTS_PATH` | `./weights/best_net.pt` | the champion (self-play generator) |

### Anchored evaluation (absolute ELO)
| Parameter | Value | Meaning |
|---|---|---|
| `ANCHOR_EVAL_EVERY` | 10 | how often to measure, in cycles (0 = never) |
| `ANCHOR_EVAL_GAMES` | 60 | games per anchor |
| `ANCHOR_ARCHIVE_EVERY` | 10 | how often to freeze the champion as an anchor, in cycles |
| `ANCHOR_KEEP` | 2 | how many anchor checkpoints to keep |

### Syzygy tablebases — environment variables
| Env | Default | Meaning |
|---|---|---|
| `SYZYGY_PATH` | "" (off) | `.rtbw`/`.rtbz` folder (adjudication, Part 1) |
| `SYZYGY_RESCORE` | off | policy rescoring with DTZ (Part 2, needs DTZ) |
| `SYZYGY_RESCORE_PLIES` | 8 | endgame samples per game |

### PGN export — environment variable
| Env | Default | Meaning |
|---|---|---|
| `CONDUCTOR_SAVE_PGN` | off | writes the games played to `saved_games_pgn/*.pgn` (one file per thread per cycle, explore and arena). Off by default: training reads the `.npz`, so the PGNs only serve to inspect what the engine plays. |

### Game rules / exploration (unchanged)
`BOOK_PROB=0.6`, `BOOK_PLIES=12`, `MAX_PLIES=200`, quickdraw `120`/`100`
(explore/arena), resign (`RESIGN_AFTER_PLIES=24`, `RESIGN_VALUE=-0.90`,
`RESIGN_CONSEC_PLY=8`), `MAX_SAMPLES_PER_GAME=180`, `POLICY_SMOOTH_EPS=0.03`,
`BASE_SEED=42`.

### Compute budget (games/cycle, single 4090)
| Phase | Games/cycle | Notes |
|---|---|---|
| EXPLORE | 1000 | training data (the dominant cost) |
| ARENA | 96 | ~10% overhead, win-rate-threshold gating |
| ANCHOR EVAL | ~18 (amortized) | ≈ (1 + `ANCHOR_KEEP`) · `ANCHOR_EVAL_GAMES` / `ANCHOR_EVAL_EVERY` |

At `CYCLES=1000` the run totals ~1,000,000 self-play games. On a single
RTX 4090 that is estimated at **~102 days** of continuous compute — the
reason the full run was never carried out for this thesis. Re-measure on
your own hardware with `bench selfplay --backend libtorch --weights-jit
<path>`, which prints games/hour and the extrapolated duration.

Robustness/resume: the run writes `run_state.json` + phase markers (resumes
from the right cycle/phase after an interruption), a timestamped log, and
`cycle_summary.csv`. See the resume section in `conductor.py`.

---

## 11. Native execution on Windows — tooling and robustness fixes

The long run can run **natively on Windows** (not just Linux). In that case
the PowerShell scripts at the repo root are used — **`build.ps1`** (MSVC +
LibTorch build) and **`preflight.ps1`** (pre-run validation) — instead of
`preflight.sh`.

> Toolchain: on Windows the official LibTorch is built with **MSVC**, so the
> **Visual Studio Build Tools (`cl.exe`)** toolchain is required — NOT
> MinGW/MSYS2 (incompatible ABI). CUDA/cuDNN as in §3, with the same tag as
> PyTorch.

Three fixes make the pipeline robust on Windows (the first two in
`train.py`/`conductor.py`, the third in `build.ps1`):

1. **`torch.compile` disabled on Windows** (`train.py`). With
   `mode="max-autotune"`, inductor/Triton compiles *lazily* on the first
   forward pass, **outside** the `try/except`: on Windows this often fails
   (which would kill training at cycle 1) or gets stuck in autotuning. The
   `os.name != "nt"` guard forces **eager** mode on Windows; nothing changes
   on Linux/dev. Performance impact is **negligible**: `torch.compile` only
   affects training (`EPOCHS=1`, a few dozen steps/cycle), not self-play/arena
   (C++/LibTorch) which dominates wall-clock time; with such short training
   runs the autotuning warmup wouldn't pay off anyway.

2. **UTF-8 reading of the engine's stdout** (`conductor.py`, `run_logged`).
   `subprocess.Popen(..., text=True)` without `encoding` would use **cp1252**
   on Windows: a non-ASCII byte would raise a `UnicodeDecodeError`,
   interrupting the run. Now `encoding="utf-8", errors="replace"` — always
   decodes, never crashes.

3. **Selecting the most recent executable** (`build.ps1`). The Visual Studio
   generator produces the exe in `build\Release\`; `build.ps1` normalizes it
   into `build\` (where `conductor.py` looks for it). The search now sorts by
   date (`Sort-Object LastWriteTime -Descending`): on a rebuild without
   cleaning `build\`, this avoids picking up the **old** exe already copied
   into `build\`.
