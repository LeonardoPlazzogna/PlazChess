r"""
The network with its weights stored in 16 bits and turned back into 32 bits
when ONNX Runtime loads it: the same computation on weights rounded to about
three and a half significant digits, in half the file.

    python -B uci/half.py <folder of model.py> <checkpoint.pt> <positions.f32> <check.bin> <out.onnx>

<positions.f32>: encoded positions, float32, 105x8x8 each; 2,000 of them
compare the 16-bit network with the original. <check.bin>: the 16 inputs of
uci/models/lr1-c1000.onnx.check.bin. Batch normalisation is folded into the
convolutions. Inputs and outputs are the 32-bit network's: planes
[B,105,8,8] -> p_from, p_delta, wdl, moves_left, promo. Also writes
<out>.check_outputs.bin, this network's PyTorch outputs on <check.bin>, for
uci/check_backend.
"""
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NAMES = ["p_from", "p_delta", "wdl", "moves_left", "promo"]


def load_net(code, ckpt):
    sys.path.insert(0, code)
    from model import PolicyValueNetFactored
    try:
        state = torch.jit.load(ckpt, map_location="cpu").eval().state_dict()
    except RuntimeError:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = state.get("model", state) if isinstance(state, dict) else state
    net = PolicyValueNetFactored(channels=256, n_blocks=15, in_planes=105, promo_head=True).eval()
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"the checkpoint does not fit LR1's network: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return net


def fold(conv, bn):
    """A convolution with its batch normalisation folded in: weight and bias."""
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s[:, None, None, None]
    b = bn.bias - bn.running_mean * s
    if conv.bias is not None:
        b = b + conv.bias * s
    return w.detach().clone(), b.detach().clone()


class Float(nn.Module):
    """The original network, with the outputs of the exported one."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, planes):
        net = self.net
        x = net.trunk(net.stem(planes))
        p_from = net.p_from_head(x).flatten(1)
        p_delta = net.p_delta_head(x).flatten(2)
        h = F.relu(net.v_fc1(net.v_head(x).flatten(1)))
        promo = net.promo_head(x[:, :, 6:7, :]).flatten(2).permute(0, 2, 1).reshape(-1, 8, 3, 4)
        return p_from, p_delta, net.wdl_fc(h), F.softplus(net.mlh_fc(h)), promo


class ToFloat(torch.autograd.Function):
    """A 16-bit weight turned into 32 bits: a Cast node on the stored
    initializer, which ONNX Runtime folds away when it loads the network."""

    @staticmethod
    def forward(ctx, t):
        return t.to(torch.float32)

    @staticmethod
    def symbolic(g, t):
        return g.op("Cast", t, to_i=1)  # 1: FLOAT


class Half(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.count = 0

        def put(t):
            name = f"w{self.count}"
            self.count += 1
            self.register_buffer(name, t.detach().to(torch.float16))
            return name

        def conv(c, bn=None):
            w, b = fold(c, bn) if bn is not None else (c.weight, c.bias)
            return put(w), (put(b) if b is not None else None), c.padding[0]

        def lin(m):
            return put(m.weight), put(m.bias)

        self.stem = conv(net.stem[0], net.stem[1])
        self.blocks = [(conv(b.c1, b.b1), conv(b.c2, b.b2), lin(b.se.fc1), lin(b.se.fc2)) for b in net.trunk]
        self.p_from = (conv(net.p_from_head[0], net.p_from_head[1]), conv(net.p_from_head[3]))
        self.p_delta = (conv(net.p_delta_head[0], net.p_delta_head[1]), conv(net.p_delta_head[3]))
        self.v = conv(net.v_head[0], net.v_head[1])
        self.v_fc1, self.wdl_fc, self.mlh_fc = lin(net.v_fc1), lin(net.wdl_fc), lin(net.mlh_fc)
        self.promo = (conv(net.promo_head[0], net.promo_head[1]), conv(net.promo_head[3]))

    def w(self, name):
        return ToFloat.apply(getattr(self, name))

    def conv(self, x, spec):
        w, b, pad = spec
        return F.conv2d(x, self.w(w), self.w(b) if b else None, padding=pad)

    def lin(self, x, spec):
        return F.linear(x, self.w(spec[0]), self.w(spec[1]))

    def forward(self, planes):
        x = F.relu(self.conv(planes, self.stem))
        for c1, c2, fc1, fc2 in self.blocks:
            y = F.relu(self.conv(x, c1))
            y = self.conv(y, c2)
            s = torch.sigmoid(self.lin(F.relu(self.lin(y.mean(dim=(2, 3)), fc1)), fc2))
            x = F.relu(x + y * s[:, :, None, None])
        p_from = self.conv(F.relu(self.conv(x, self.p_from[0])), self.p_from[1]).flatten(1)
        p_delta = self.conv(F.relu(self.conv(x, self.p_delta[0])), self.p_delta[1]).flatten(2)
        h = F.relu(self.conv(x, self.v)).mean(dim=(2, 3))
        h = F.relu(self.lin(h, self.v_fc1))
        wdl = self.lin(h, self.wdl_fc)
        mlh = F.softplus(self.lin(h, self.mlh_fc))
        promo = self.conv(F.relu(self.conv(x[:, :, 6:7, :], self.promo[0])), self.promo[1])
        promo = promo.flatten(2).permute(0, 2, 1).reshape(-1, 8, 3, 4)
        return p_from, p_delta, wdl, mlh, promo


def run(model, x):
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), 200):
            outs.append(model(x[start:start + 200]))
    return [torch.cat(t) for t in zip(*outs)]


def compare(ref, out):
    """Same move on top, and how far apart the evaluations are."""
    def top(o):
        joint = F.log_softmax(o[0], 1)[:, :, None] + F.log_softmax(o[1], 2)
        return joint.flatten(1).argmax(1)

    def value(o):
        p = F.softmax(o[2], 1)
        return p[:, 0] - p[:, 2]

    same = (top(ref) == top(out)).float().mean().item()
    dv = (value(ref) - value(out)).abs()
    return same, dv.mean().item(), torch.quantile(dv, 0.99).item(), dv.max().item()


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    code, ckpt, positions, check, out = (os.path.abspath(a) for a in sys.argv[1:])
    net = load_net(code, ckpt)
    half = Half(net).eval()
    x = torch.from_numpy(np.fromfile(positions, dtype="<f4").reshape(-1, 105, 8, 8))
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    test = x[perm[1024:3024]]
    same, dv_mean, dv_99, dv_max = compare(run(Float(net).eval(), test), run(half, test))
    print(f"16-bit network in PyTorch vs the original, {len(test)} positions: same move on top {same:.1%}; "
          f"evaluation (win - loss, from -1 to 1) apart by {dv_mean:.5f} on average, {dv_99:.5f} at the 99th "
          f"percentile, {dv_max:.5f} at most")

    try:
        import onnx  # noqa: F401
    except ImportError:  # the exporter needs the package only for onnxscript functions
        from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
        onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
    # no constant folding: it would fold the casts and store 32 bits again
    with torch.no_grad():
        torch.onnx.export(half, (test[:8],), out, dynamo=False, opset_version=17, do_constant_folding=False,
                          input_names=["planes"], output_names=NAMES,
                          dynamic_axes={k: {0: "batch"} for k in ["planes", *NAMES]})
    print(f"ONNX: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")

    xc = torch.from_numpy(np.fromfile(check, dtype="<f4").reshape(-1, 105, 8, 8))
    with torch.no_grad():
        ref = half(xc)
    np.concatenate([t.flatten().numpy() for t in ref]).astype("<f4").tofile(out + ".check_outputs.bin")
    print(f"PyTorch outputs on {len(xc)} check inputs: {out}.check_outputs.bin")


if __name__ == "__main__":
    main()
