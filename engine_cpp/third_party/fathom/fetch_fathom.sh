#!/usr/bin/env bash
# Downloads the Fathom files (jdart1/Fathom, at COMMIT) needed by
# src/syzygy.cpp. Run once on the target machine (with network access).
set -eu
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT="c9c6fef0dddc05d2e242c183acf5833149ab676d"
BASE="https://raw.githubusercontent.com/jdart1/Fathom/$COMMIT/src"
for f in tbprobe.c tbprobe.h tbconfig.h tbchess.c stdendian.h; do
    echo "downloading $f ..."
    curl -fL --retry 3 -o "$DIR/$f" "$BASE/$f"
done
echo "OK: Fathom $COMMIT in $DIR"
echo "Now: cmake -B build -DWITH_SYZYGY=ON ... && cmake --build build -j"
