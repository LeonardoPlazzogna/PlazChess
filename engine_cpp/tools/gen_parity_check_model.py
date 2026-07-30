# Generates the artifacts for the numerical comparison of LibTorch (C++) vs
# PyTorch (Python) on the exact same model and input — the acceptance
# criterion for the C++ inference backend (tolerance ~1e-4 in fp32, CPU
# device to avoid fp16/CUDA nondeterminism in this test).
#
# Usage: run from the project folder (where model.py lives):
#   python engine_cpp/tools/gen_parity_check_model.py
#
# Produces, in the current folder:
#   test_input.bin      - [1,105,8,8] float32 raw tensor (fixed input, seed=0)
#   test_model_jit.pt   - the same model, traced (format read by LibTorchBackend)
# And prints to stdout the Python reference values to compare against the
# output of tools/parity_check_libtorch.cpp.

import os
import sys

import numpy as np
import torch

# Adds the project root (two levels above this file: engine_cpp/tools/ ->
# engine_cpp/ -> root) to sys.path, so the script finds model.py regardless
# of the folder it's launched from (Python puts the SCRIPT's folder in
# sys.path[0], not the cwd).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from model import PolicyValueNetFactored

torch.manual_seed(0)
np.random.seed(0)

# Must match feature::INPUT_PLANES in engine_cpp/include/feature_config.hpp
# (18 current + HISTORY_LEN*12 history + 2 repetitions + 1 fifty = 105 with HISTORY_LEN=7).
IN_PLANES = 105

net = PolicyValueNetFactored(in_planes=IN_PLANES).eval()

x_np = np.random.randn(1, IN_PLANES, 8, 8).astype(np.float32)
x_np.tofile("test_input.bin")

with torch.no_grad():
    dummy = torch.randn(1, IN_PLANES, 8, 8)
    traced = torch.jit.trace(net, dummy)
    traced.save("test_model_jit.pt")

    x = torch.from_numpy(x_np)
    from_logits, delta_logits, value = net(x)

print("=== Python reference (compare with parity_check_libtorch's output) ===")
print("from_logits[0, :5]      =", from_logits[0, :5].tolist())
print("delta_logits[0, 0, :5]  =", delta_logits[0, 0, :5].tolist())
print("value                   =", value.item())
print("===============================================================================")
print("Files written: test_input.bin, test_model_jit.pt")
