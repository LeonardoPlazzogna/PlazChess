#!/bin/bash
# Builds PlazChess UCI for Linux x64 with g++ and the official ONNX Runtime
# package, without CMake; run it in Linux (or in WSL on Windows):
#   bash uci/build_linux.sh   -> uci/build-linux/plazchess, perft, check_backend
# CXX picks the compiler (g++ by default).
# Same sources and flags as build.sh. The C++ runtime is linked statically;
# ONNX Runtime stays a shared library, shipped next to the program and found
# through the rpath $ORIGIN.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
E="$ROOT/engine_cpp"
ORT="$ROOT/uci/third_party/onnxruntime-linux-x64-1.30.1"
TGZ="$ROOT/uci/third_party/download-linux/onnxruntime-linux-x64-1.30.1.tgz"
# ARCH: the processors the engine's own code is compiled for. x86-64-v2 by
# default, every 64-bit processor of the last fifteen years: the BMI2
# intrinsics of movegen.cpp then come from uci/portable. x86-64-v3 (AVX2,
# BMI2) builds into build-linux-x86-64-v3 with the processor's own
# instructions. ONNX Runtime picks its own code for the processor either way.
ARCH="${ARCH:-x86-64-v2}"
EXTRA=(-I "$ROOT/uci/portable")
OUT="$ROOT/uci/build-linux"
if [ "$ARCH" = "x86-64-v3" ]; then EXTRA=(); OUT="$ROOT/uci/build-linux-x86-64-v3"; fi
CXX="${CXX:-g++}"
[ -d "$ORT" ] || tar -xzf "$TGZ" -C "$ROOT/uci/third_party"
mkdir -p "$OUT"
NET="$(tr -d '[:space:]' < "$ROOT/uci/VERSION")"  # the network, e.g. c1000: engine and file names

SRC="chess_position movegen zobrist engine_init opening_book san encoder mcts_tree mcts_search untried_pool \
     evaluator_material policy_targets heuristic_tables heuristic_evaluator inference_engine inference_evaluator"
FILES=()
for s in $SRC; do FILES+=("$E/src/$s.cpp"); done
BASE=()
for s in chess_position movegen zobrist engine_init opening_book san encoder; do BASE+=("$E/src/$s.cpp"); done

FLAGS=(-std=c++20 -O3 -ffast-math -march="$ARCH" "${EXTRA[@]}" -funroll-loops -DNDEBUG -pthread -DPLAZ_NET="\"$NET\""
       -I "$E/include" -I "$E/third_party/concurrentqueue" -I "$ROOT/uci" -I "$ORT/include")
LINK=(-static-libstdc++ -static-libgcc -L "$ORT/lib" -lonnxruntime -Wl,-rpath,'$ORIGIN')

"$CXX" "${FLAGS[@]}" "$ROOT/uci/plazchess_uci.cpp" "$ROOT/uci/onnx_backend.cpp" "${FILES[@]}" "${LINK[@]}" \
    -o "$OUT/plazchess"
"$CXX" "${FLAGS[@]}" "$E/tools/perft.cpp" "${BASE[@]}" -static-libstdc++ -static-libgcc -o "$OUT/perft"
"$CXX" "${FLAGS[@]}" "$ROOT/uci/check_backend.cpp" "$ROOT/uci/onnx_backend.cpp" "${LINK[@]}" -o "$OUT/check_backend"
cp -L "$ORT/lib/libonnxruntime.so.1" "$OUT/"
echo "built $OUT/plazchess"
