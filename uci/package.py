"""Puts together what a person downloads: one folder and one archive per system,
with the engine, ONNX Runtime, the network and the licences.
    python uci/package.py windows   -> uci/dist/PlazChess-LR1-<net>-windows-x64/ and .zip
    python uci/package.py linux     -> uci/dist/PlazChess-LR1-<net>-linux-x64/ and .tar.gz
<net> is uci/VERSION (c1000). One package per system, with the
network with its weights in 16 bits (uci/models/lr1-<net>-half.onnx, made by
uci/half.py), half the download of the 32-bit one, under the name the
engine looks for. Run the matching build first (uci/build.sh,
uci/build_linux.sh).
"""
import os
import shutil
import sys
import tarfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "uci", "VERSION")) as f:
    NET = f.read().strip()
NETWORK = f"plazchess-lr1-{NET}.onnx"
MSYS_LICENSES = "C:/msys64/ucrt64/share/licenses"  # MinGW-w64 and GCC, as MSYS2 ships them

# The runtime libraries linked into the program: their licences travel with it.
GCC_RUNTIME = {
    "gcc-runtime-COPYING.RUNTIME.txt": MSYS_LICENSES + "/gcc-libs/COPYING.RUNTIME",
    "gcc-runtime-COPYING3.txt": MSYS_LICENSES + "/gcc-libs/COPYING3",
}
TARGETS = {
    "windows": {
        "ort": "uci/third_party/onnxruntime-win-x64-1.30.1",
        "files": {"plazchess.exe": "uci/build/plazchess.exe",
                  "onnxruntime.dll": "uci/third_party/onnxruntime-win-x64-1.30.1/lib/onnxruntime.dll"},
        "program": "plazchess.exe",
        "runtime": "onnxruntime.dll",
        "system": """Windows 10 or 11, 64-bit, and Microsoft's Visual C++ Redistributable for
x64, which most computers already have. If it is missing, the engine says
so in the chess program's engine log; it is free from Microsoft:
https://aka.ms/vs/17/release/vc_redist.x64.exe""",
        "licences": {
            **GCC_RUNTIME,
            "mingw-w64-runtime-COPYING.txt": MSYS_LICENSES + "/crt/COPYING.MinGW-w64-runtime.txt",
            "winpthreads-COPYING.txt": MSYS_LICENSES + "/libwinpthread/COPYING",
        },
    },
    "linux": {
        "ort": "uci/third_party/onnxruntime-linux-x64-1.30.1",
        "files": {"plazchess": "uci/build-linux/plazchess",
                  "libonnxruntime.so.1": "uci/build-linux/libonnxruntime.so.1"},
        "program": "plazchess",
        "runtime": "libonnxruntime.so.1",
        "system": "64-bit Linux with glibc 2.38 or newer: Ubuntu 24.04, Debian 13, Fedora 39\nor later",
        "licences": dict(GCC_RUNTIME),
    },
}

README = """PlazChess LR1-{net}: a chess engine that learned by playing against itself
=========================================================================

This folder is a UCI engine: load {program} in a chess program such as
En Croissant, Cute Chess or Arena ("add engine" / "new engine", then choose
{program}). Keep the three files together: {program},
{runtime} and {network} (the network).

What it needs
  {system_indented}
  Any 64-bit Intel or AMD processor from about 2010 on; no graphics card.

How it plays
  On a recent laptop it does about 100 simulations per second. With no
  clock it runs 600 simulations a move, the search of its matches against
  Stockfish: a few seconds. With a clock it shares out its time by itself,
  and plans never to use more than a third of what it has left (it checks
  the time every 32 simulations: on a slow computer it can go a little
  beyond).

Options
  Simulations   simulations per move when no clock is given (default 600)
  Threads       processor threads for the network (0: chosen automatically)
  MoveOverhead  milliseconds kept back on each move for the program (100)
  Network       the network file ({network})
  MateSolver    proves short mates in its search and plays the shortest (on)
  MovesLeft     once the game is decided, the move that ends it sooner when
                winning, later when losing, from the network's estimate of
                the moves left (on)

Good to know
  - Analysis ("infinite") goes on until it is stopped, with its line once
    a second; it answers "stop" within about a third of a second.
  - It does not search "depth" by depth: a depth limit is ignored and it
    runs its simulations.
  - The network looks at the seven positions before the current one. A
    position set up from a FEN, without the moves that led to it, is judged
    with less information, and endgames especially can be misjudged.
  - It always chooses the same opening moves; for variety, use the chess
    program's opening book.
  - It has no endgame tablebases: it plays every endgame by itself. Its
    matches against Stockfish left endgames of few pieces to the tablebases.
    Replayed against Stockfish, the 61 endgames the tablebases had given it
    as won at levels 2300, 2600 and 2900, each played twice, ended in 121
    wins out of 122, with mate in 14 plies as a rule (the median); the one
    draw came in a pawn endgame, by the fifty-move rule. Without MateSolver
    and MovesLeft it won 120, in about 20 plies.
  - The network keeps its numbers in 16 bits instead of the 32 they were
    trained in: half the download, the same speed, and the same move as the
    original in all 200 positions taken from its games against Stockfish.

The engine is the one of LR1, PlazChess's long training run: the same code,
with the settings of its matches against Stockfish plus MateSolver and
MovesLeft, and the network on ONNX Runtime instead of PyTorch.

Licences
  PlazChess, its code and its network: MIT (licenses/PlazChess-LICENSE.txt).
  ONNX Runtime: MIT, Microsoft (licenses/onnxruntime-*).
  The other files in licenses: the libraries built into the program.
"""


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else ""
    if target not in TARGETS or len(sys.argv) != 2:
        raise SystemExit("usage: python uci/package.py windows|linux")
    t = TARGETS[target]
    name = f"PlazChess-LR1-{NET}-{target}-x64"
    dist = os.path.join(ROOT, "uci", "dist")
    out = os.path.join(dist, name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "licenses"))
    for dst, src in t["files"].items():
        shutil.copy2(os.path.join(ROOT, src), os.path.join(out, dst))
    shutil.copy2(os.path.join(ROOT, f"uci/models/lr1-{NET}-half.onnx"), os.path.join(out, NETWORK))
    licences = {
        "PlazChess-LICENSE.txt": "LICENSE",
        "onnxruntime-LICENSE.txt": t["ort"] + "/LICENSE",
        "onnxruntime-ThirdPartyNotices.txt": t["ort"] + "/ThirdPartyNotices.txt",
        "concurrentqueue-LICENSE.md": "engine_cpp/third_party/concurrentqueue/LICENSE.md",
        **t["licences"],
    }
    for dst, src in licences.items():
        shutil.copy2(os.path.join(ROOT, src), os.path.join(out, "licenses", dst))
    text = README.format(net=NET, program=t["program"], runtime=t["runtime"], network=NETWORK,
                         system_indented=t["system"].replace("\n", "\n  "))
    with open(os.path.join(out, "README.txt"), "w", newline="\r\n" if target == "windows" else "\n") as f:
        f.write(text)

    # the archive; on Linux the program and the library keep their execute bit
    names = sorted(os.path.relpath(os.path.join(d, f), dist) for d, _, fs in os.walk(out) for f in fs)
    if target == "windows":
        archive = out + ".zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for n in names:
                z.write(os.path.join(dist, n), n.replace(os.sep, "/"))
    else:
        archive = out + ".tar.gz"
        executable = {t["program"], t["runtime"]}

        def mode(info):
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            leaf = os.path.basename(info.name)
            info.mode = 0o755 if info.isdir() or leaf in executable else 0o644
            return info

        with tarfile.open(archive, "w:gz", compresslevel=9) as z:
            z.add(out, name, filter=mode)
    size = lambda p: os.path.getsize(p) / 1e6
    total = sum(size(os.path.join(dist, n)) for n in names)
    print(f"{name}: folder {total:.1f} MB, archive {size(archive):.1f} MB")
    for n in names:
        print(f"  {size(os.path.join(dist, n)):7.2f} MB  {n}")


if __name__ == "__main__":
    main()
