#!/bin/bash
# Builds PlazChess UCI for Windows x64 with MSYS2's g++ (UCRT64) and the
# official ONNX Runtime package, without CMake and without LibTorch:
#   bash uci/build.sh        -> uci/build/plazchess.exe, uci/build/check_backend.exe
# Only the files of engine_cpp the UCI engine needs are compiled, for any
# 64-bit processor (ARCH below) instead of -march=native. The C++ runtime is
# linked statically and onnxruntime.dll is loaded at run time, so the program
# starts on any Windows and says what is missing if ONNX Runtime cannot start.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
E="$ROOT/engine_cpp"
ORT="$ROOT/uci/third_party/onnxruntime-win-x64-1.30.1"
# ARCH: the processors the engine's own code is compiled for. x86-64-v2 by
# default, every 64-bit processor of the last fifteen years: the BMI2
# intrinsics of movegen.cpp then come from uci/portable. x86-64-v3 (AVX2,
# BMI2) builds into build-x86-64-v3 with the processor's own instructions.
# ONNX Runtime picks its own code for the processor either way.
ARCH="${ARCH:-x86-64-v2}"
EXTRA=(-I "$ROOT/uci/portable")
OUT="$ROOT/uci/build"
if [ "$ARCH" = "x86-64-v3" ]; then EXTRA=(); OUT="$ROOT/uci/build-x86-64-v3"; fi
mkdir -p "$OUT"
NET="$(tr -d '[:space:]' < "$ROOT/uci/VERSION")"  # the network, e.g. c1000: engine and file names
export PATH="/c/msys64/ucrt64/bin:$PATH"

SRC="chess_position movegen zobrist engine_init opening_book san encoder mcts_tree mcts_search untried_pool \
     evaluator_material policy_targets heuristic_tables heuristic_evaluator inference_engine inference_evaluator"
FILES=()
for s in $SRC; do FILES+=("$E/src/$s.cpp"); done

FLAGS=(-std=c++20 -O3 -ffast-math -march="$ARCH" "${EXTRA[@]}" -funroll-loops -DNDEBUG -pthread -DPLAZ_NET="\"$NET\""
       -I "$E/include" -I "$E/third_party/concurrentqueue" -I "$ROOT/uci" -I "$ORT/include")
# onnxruntime.dll is loaded at run time (onnx_backend.cpp), not linked
LINK=(-static)

g++ "${FLAGS[@]}" "$ROOT/uci/plazchess_uci.cpp" "$ROOT/uci/onnx_backend.cpp" "${FILES[@]}" "${LINK[@]}" \
    -o "$OUT/plazchess.exe"
g++ "${FLAGS[@]}" "$ROOT/uci/check_backend.cpp" "$ROOT/uci/onnx_backend.cpp" "${LINK[@]}" -o "$OUT/check_backend.exe"
cp "$ORT/lib/onnxruntime.dll" "$OUT/"
echo "built $OUT/plazchess.exe"
