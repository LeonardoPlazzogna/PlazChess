import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block: per-channel recalibration.

    "Squeeze": spatial global average pooling -> a descriptor [B, C].
    "Excitation": two FCs (bottleneck) + sigmoid -> a per-channel gate in [0,1].
    The output rescales each channel of the feature map, giving the network a
    global per-channel context.
    """
    def __init__(self, ch: int, reduced: int | None = None):
        super().__init__()
        if reduced is None:
            reduced = max(ch // 8, 8)  # bottleneck: 32 channels for ch=256
        self.fc1 = nn.Linear(ch, reduced)
        self.fc2 = nn.Linear(reduced, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))          # squeeze: [B, C]
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))  # per-channel gate in [0,1]
        return x * s.view(b, c, 1, 1)   # excitation: rescale the channels


class ResidualBlock(nn.Module):
    """
    2-layer residual block on (B, C, 8, 8) tensors, with Squeeze-Excitation.

    Structure:
        x ── Conv3x3 ─ BN ─ ReLU ─ Conv3x3 ─ BN ─ SE ─(+x)─ ReLU ─→ out

    Notes:
        - Padding=1 keeps the spatial size (8x8).
        - No projection on the skip connection (in/out channels are equal).
        - The SE gate is applied to the block's output before the residual sum.
    """
    def __init__(self, ch: int, se_reduced: int | None = None):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.se = SqueezeExcitation(ch, reduced=se_reduced)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        y = self.se(y)                  # per-channel recalibration
        return F.relu(x + y)


class PolicyValueNetFactored(nn.Module):
    """
    Policy-Value network with a factored policy for games on an 8x8 grid.

    Input:
        x: float tensor of shape [B, in_planes, 8, 8]

    Output (default):
        p_from:  logits over from-squares, [B, 64]
        p_delta: logits over to-squares conditioned on the from-square, [B, 64, 64]
        value:   scalar value in [-1, 1], [B, 1]

    Extended output (forward(x, return_aux=True)):
        (p_from, p_delta, value, wdl_logits[B,3], moves_left[B,1])

    With promo_head=True (underpromotions) both end with one more output:
        promo:   logits of the promoted piece, [B, 8, 3, 4]
    see the promotion head below.

    --- Input representation ---
    `in_planes` comes from the data (train.py). The C++ encoder produces 105
    planes (engine_cpp/include/feature_config.hpp, HISTORY_LEN=7):
        0-17    current position (12 pieces + side to move + 4 castling + EP)
        18-101  7 past positions x 12 piece-planes each (from most recent)
        102-103 repetition planes (position already seen >=1 / >=2 times)
        104     50-move counter (halfmove_clock/100, broadcast over the whole 8x8)
    feature_config.hpp is the single source of the plane count, for both the
    encoder and the .npz shape.

    --- WDL + Moves-Left head ---
    The value head emits 3 WDL logits (win/draw/loss). The scalar `value` at
    index [2] is derived from them as P(win) - P(loss) - contempt * P(draw),
    in [-1,1]. The Moves-Left head (MLH) predicts the remaining plies (>=0).
    train.py trains both through forward(..., return_aux=True): the WDL
    cross-entropy (target derived from Z) and the MLH loss.
    """
    def __init__(self, channels: int = 256, n_blocks: int = 10, n_to_squares: int = 64,
                 in_planes: int = 18, contempt: float = 0.0, promo_head: bool = False):
        super().__init__()
        self.n_to_squares = n_to_squares
        self.in_planes = in_planes
        # Contempt (draw aversion): subtracts contempt*P(draw) from the scalar
        # value derived from the WDL. 0.0 = neutral. A plain float, not a
        # parameter: it is not in the state_dict and is frozen into the graph
        # at JIT tracing time. It changes the value the C++ MCTS reads, not the
        # WDL cross-entropy.
        self.contempt = float(contempt)
        ch4 = channels // 4  # 64 by default
        ch2 = channels // 2  # 128 by default

        # ----- Shared convolutional trunk -----
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResidualBlock(channels) for _ in range(n_blocks)])

        # ----- Factored policy heads -----
        self.p_from_head = nn.Sequential(
            nn.Conv2d(channels, ch4, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch4),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch4, 1, kernel_size=1, bias=True),
        )
        # 64 output channels = From square; spatial H×W = To square.
        # forward() flattens to [B, 64(From), 64(To)] without transposing.
        self.p_delta_head = nn.Sequential(
            nn.Conv2d(channels, ch2, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch2, n_to_squares, kernel_size=1, bias=True),
        )

        # ----- Value heads: shared trunk -> WDL + Moves-Left -----
        self.v_head = nn.Sequential(
            nn.Conv2d(channels, ch4, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.v_fc1 = nn.Linear(ch4, channels)
        self.wdl_fc = nn.Linear(channels, 3)   # WDL logits: [win, draw, loss]
        self.mlh_fc = nn.Linear(channels, 1)   # moves-left (remaining plies, >=0)

        # ----- Initialization -----
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                nn.init.zeros_(m.bias)

        # ----- Promotion head (underpromotions), only with promo_head -----
        # P(piece | promotion) from the features of the 8 squares of the side
        # to move's 7th rank (row 6: the canonical frame has the side to move
        # playing up), for 3 directions (to-file - from-file + 1) x 4 pieces
        # (queen, rook, bishop, knight): [B, 8, 3, 4], the engine's
        # PROMO_HEAD_SIZE layout (move.hpp). Built and initialized after
        # everything else, so that the rest of the network draws the same
        # random numbers with or without it.
        self.promo_head = None
        if promo_head:
            self.promo_head = nn.Sequential(
                nn.Conv2d(channels, ch4, kernel_size=1, bias=False),
                nn.BatchNorm2d(ch4),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch4, 3 * 4, kernel_size=1, bias=True),
            )
            for m in self.promo_head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            # It starts from the heuristic evaluator's shares of a promotion
            # (heuristic_evaluator.cpp: queen 1, rook 0.02, bishop 0.01, knight
            # 0.05, i.e. 93% to the queen) for every position: the last layer's
            # weights at 0.
            with torch.no_grad():
                last = self.promo_head[-1]
                last.weight.zero_()
                last.bias.copy_(torch.log(torch.tensor([1.0, 0.02, 0.01, 0.05])).repeat(3))

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        x = self.stem(x)
        x = self.trunk(x)

        # From-square logits: [B, 1, 8, 8] → [B, 64]
        p_from = self.p_from_head(x).flatten(1)

        # Delta logits: [B, 64(From), 8, 8] → [B, 64(From), 64(To)]
        p_delta = self.p_delta_head(x).flatten(2)

        # Shared value trunk: pool [B, ch4, 8, 8] → [B, ch4]
        h = self.v_head(x).flatten(1)
        h = F.relu(self.v_fc1(h))

        wdl_logits = self.wdl_fc(h)              # [B, 3]
        moves_left = F.softplus(self.mlh_fc(h))  # [B, 1], >= 0

        # Scalar value DERIVED from the WDL, with explicit contempt:
        #   value = P(win) - P(loss) - contempt * P(draw)
        # At contempt=0 this is the expectation E[value] = P(win)-P(loss) ∈ [-1,1]
        # (no change). With contempt>0 a pure draw is worth -contempt (slightly
        # losing), pushing the search to avoid draws. The clamp keeps the value
        # in [-1,1] even for contempt close to 1 (with contempt<=0 it's a no-op
        # anyway). Keeps the inference contract (scalar at [2]).
        wdl_p = F.softmax(wdl_logits, dim=1)
        value = wdl_p[:, 0:1] - wdl_p[:, 2:3] - self.contempt * wdl_p[:, 1:2]  # [B, 1]
        value = torch.clamp(value, -1.0, 1.0)

        out = (p_from, p_delta, value, wdl_logits, moves_left) if return_aux else (p_from, p_delta, value)
        if self.promo_head is None:
            return out
        # The 7th rank [B, C, 1, 8] -> [B, 12, 8] -> [B, 8(file), 3(direction), 4(piece)]
        promo = self.promo_head(x[:, :, 6:7, :]).flatten(2).permute(0, 2, 1).reshape(-1, 8, 3, 4)
        return out + (promo,)


# Backward-compatibility alias for existing imports (train.py: PolicyValueNet)
PolicyValueNet = PolicyValueNetFactored
