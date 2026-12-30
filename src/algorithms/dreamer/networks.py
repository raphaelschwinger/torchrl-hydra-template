"""Networks TorchRL does not ship: the image encoder and decoder of the official Atari
config (max-pooling and nearest-neighbour upsampling instead of strided convolutions),
and the linear projector of the decoder-free variants.

Adapted from https://github.com/NM512/r2dreamer (MIT).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def weight_init_(m: nn.Module) -> None:
    """Official DreamerV3 init: fan-in truncated normal weights, zero biases."""
    weight = getattr(m, "weight", None)
    if weight is None or isinstance(m, nn.RMSNorm):
        return
    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
    std = 1.1368 / math.sqrt(fan_in)
    nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


class Projector(nn.Linear):
    """Bias-free linear map with the DreamerV3 init."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        weight_init_(self)


class BlockLinear(nn.Module):
    """Block-wise linear layer. Weights are ``(O/G, I/G, G)``, which fits torch's fan-in."""

    def __init__(self, in_ch: int, out_ch: int, blocks: int):
        super().__init__()
        self.blocks = blocks
        self.weight = nn.Parameter(torch.empty(out_ch // blocks, in_ch // blocks, blocks))
        self.bias = nn.Parameter(torch.empty(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unflatten(-1, (self.blocks, -1))
        return torch.einsum("...gi,oig->...go", x, self.weight).flatten(-2) + self.bias


class RMSNorm(nn.RMSNorm):
    """RMSNorm in f32 whatever the autocast dtype, as in the official code."""

    def __init__(self, size: int):
        super().__init__(size, eps=1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.normalized_shape, self.weight, self.eps).to(x.dtype)


class RMSNorm2D(RMSNorm):
    """RMSNorm over the channels of ``(N, C, H, W)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _conv(in_ch: int, out_ch: int, kernel: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2)


class ConvEncoder(nn.Module):
    """``(..., C, H, W)`` images in [0, 1] to ``(..., out_dim)``."""

    def __init__(self, config, obs_shape):
        super().__init__()
        depths = [int(config.depth) * int(m) for m in config.mults]
        in_ch, h, w = obs_shape
        layers = []
        for depth in depths:
            layers += [_conv(in_ch, depth, int(config.kernel_size)), nn.MaxPool2d(2, 2),
                       RMSNorm2D(depth), nn.SiLU()]
            in_ch, h, w = depth, h // 2, w // 2
        self.layers = nn.Sequential(*layers)
        self.out_dim = in_ch * h * w
        self.apply(weight_init_)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # NHWC in memory: RMSNorm2D's permutes keep it for the later layers.
        x = (obs - 0.5).flatten(0, -4).contiguous(memory_format=torch.channels_last)
        return self.layers(x).flatten(1).reshape(*obs.shape[:-3], self.out_dim)


class ConvDecoder(nn.Module):
    """``(state, belief)`` to ``(..., C, H, W)`` images in [0, 1]."""

    def __init__(self, config, belief_dim: int, state_dim: int, obs_shape):
        super().__init__()
        depths = [int(config.depth) * int(m) for m in config.mults]
        kernel, units, self.blocks = int(config.kernel_size), int(config.units), int(config.bspace)
        factor = 2 ** len(depths)
        # Smallest feature map, (H, W, C).
        self.min_shape = (obs_shape[1] // factor, obs_shape[2] // factor, depths[-1])
        size = math.prod(self.min_shape)
        self.sp0 = BlockLinear(belief_dim, size, self.blocks)
        self.sp1 = nn.Sequential(nn.Linear(state_dim, 2 * units), RMSNorm(2 * units), nn.SiLU())
        self.sp2 = nn.Linear(2 * units, size)
        self.sp_norm = nn.Sequential(RMSNorm(depths[-1]), nn.SiLU())
        layers, in_ch = [], depths[-1]
        for depth in reversed(depths[:-1]):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), _conv(in_ch, depth, kernel),
                       RMSNorm2D(depth), nn.SiLU()]
            in_ch = depth
        layers += [nn.Upsample(scale_factor=2, mode="nearest"), _conv(in_ch, obs_shape[0], kernel)]
        self.layers = nn.Sequential(*layers)
        self.apply(weight_init_)

    def forward(self, state: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
        batch = belief.shape[:-1]
        h, w, c = self.min_shape
        x0 = self.sp0(belief.flatten(0, -2))
        x0 = x0.reshape(-1, self.blocks, h, w, c // self.blocks)
        x0 = x0.permute(0, 2, 3, 1, 4).reshape(-1, h, w, c)
        x1 = self.sp2(self.sp1(state.flatten(0, -2))).reshape(-1, h, w, c)
        x = self.layers(self.sp_norm(x0 + x1).permute(0, 3, 1, 2))
        return torch.sigmoid(x).reshape(*batch, *x.shape[1:])
