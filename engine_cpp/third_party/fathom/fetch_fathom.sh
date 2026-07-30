#!/usr/bin/env bash
# Downloads the 3 Fathom files (jdart1/Fathom, public domain) needed by
# src/syzygy.cpp. Run once on the target machine (with network access).
set -eu
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="https://raw.githubusercontent.com/jdart1/Fathom/master/src"
for f in tbprobe.c tbprobe.h stdendian.h; do
    echo "downloading $f ..."
    curl -fL --retry 3 -o "$DIR/$f" "$BASE/$f"
done
echo "OK: Fathom in $DIR"
echo "Now: cmake -B build -DWITH_SYZYGY=ON ... && cmake --build build -j"
