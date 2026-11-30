"""Writes the PyTorch outputs saved in a .check.json as raw float32, in the
order check_backend.cpp reads them: p_from, p_delta, wdl, moves_left, promo.
    python uci/check_backend.py uci/models/lr1-c1000.onnx.check.json uci/models/check_outputs.bin
"""
import json
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src) as f:
    outputs = json.load(f)["outputs"]
values = []
for name in ["p_from", "p_delta", "wdl", "moves_left", "promo"]:
    values += outputs[name]
with open(dst, "wb") as f:
    f.write(struct.pack(f"<{len(values)}f", *values))
print(f"{len(values)} values -> {dst}")
