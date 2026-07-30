# Fathom (Syzygy probe) — vendoring

`src/syzygy.cpp` uses **Fathom** (jdart1/Fathom, *public domain*) to probe the
Syzygy tablebases. Fathom is NOT included in the repo: it needs to be
downloaded once and placed here. It's 3 files, no external dependency beyond pthread.

## What's needed (in this `engine_cpp/third_party/fathom/` folder)

- `tbprobe.c`
- `tbprobe.h`
- `stdendian.h`

From: https://github.com/jdart1/Fathom  (`src/` folder).

## How to download them

On the target machine (with network access), from the project root:

```bash
./engine_cpp/third_party/fathom/fetch_fathom.sh
```

or by hand:

```bash
cd engine_cpp/third_party/fathom
base=https://raw.githubusercontent.com/jdart1/Fathom/master/src
curl -fLO $base/tbprobe.c
curl -fLO $base/tbprobe.h
curl -fLO $base/stdendian.h
```

## Build with Syzygy

```bash
cmake -B build -DWITH_SYZYGY=ON [other options...]
cmake --build build -j
```

Without `-DWITH_SYZYGY=ON` (default), `src/syzygy.cpp` compiles as an **inert
stub** and the engine runs identically without tables — these files aren't needed.

## Syzygy tables (data, separate)

The `.rtbw`/`.rtbz` files are the actual data (not code) and must be
downloaded separately:
- 3-4-5 man: ~1 GB (start here to validate)
- 6 man: WDL ~68 GB (enough for adjudication), +DTZ ~82 GB (for optimal moves)

Convenient mirror: https://tablebase.lichess.ovh/tables/standard/

At runtime they're passed with `--syzygy-path /path/to/tables/folder` to
`selfplay_engine` (explore mode). The conductor propagates it if configured.
