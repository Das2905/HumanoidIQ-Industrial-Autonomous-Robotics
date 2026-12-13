"""PartNet: a small CNN that finds the part in the head camera's stop-zone crop (Sim-trained).

Input: 128 x 128 crop, colour (3) and height above the belt (1); the model adds pixel coordinates (CoordConv).
Outputs: part class (5 logits); the part centre as a pixel (soft-argmax over a 32 x 32 heatmap, so sub-pixel and
translation-equivariant); the heading modulo pi as (cos 2a, sin 2a), meaningful for the long parts only.
About 1.1 M parameters: trains in about 15 minutes on a laptop.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 128
HEIGHT_STEP_MM = 0.25
ROUND = ("gear", "bearing")            # rotationally symmetric: no heading


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PartNet(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.stem = nn.Sequential(block(6, 32, 2), block(32, 32), block(32, 64, 2), block(64, 64))     # 32 x 32
        self.deep = nn.Sequential(block(64, 128, 2), block(128, 128), block(128, 192, 2), block(192, 192))  # 8 x 8
        self.heat = nn.Sequential(block(64 + 192, 96), nn.Conv2d(96, 1, 1))
        self.cls = nn.Linear(192, n_classes)
        self.yaw = nn.Sequential(nn.Linear(192, 64), nn.ReLU(inplace=True), nn.Linear(64, 2))
        ys, xs = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        self.register_buffer("grid", torch.stack([xs, ys]).float().reshape(2, -1) * 4 + 2.0)   # cell centres, px
        c = torch.linspace(-1, 1, SIZE)
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("coord", torch.stack([xx, yy]).unsqueeze(0))

    def forward(self, x):
        x = torch.cat([x, self.coord.expand(x.shape[0], -1, -1, -1)], 1)    # + pixel coordinates (CoordConv)
        f32 = self.stem(x)
        f8 = self.deep(f32)
        g = f8.mean((2, 3))
        up = F.interpolate(f8, size=f32.shape[-2:], mode="bilinear", align_corners=False)
        h = self.heat(torch.cat([f32, up], 1)).flatten(1)                    # B x 1024
        w = torch.softmax(h, 1)
        uv = w @ self.grid.T                                                 # B x 2, pixels of the 128 crop
        return self.cls(g), uv, F.normalize(self.yaw(g), dim=1)


def to_tensor(rgb, height):
    """uint8 arrays (N x 128 x 128 x 3, N x 128 x 128) -> float tensor N x 4 x 128 x 128 (colour, height)."""
    rgb = torch.as_tensor(np.asarray(rgb)).float().permute(0, 3, 1, 2) / 255.0
    h = torch.as_tensor(np.asarray(height)).float().unsqueeze(1) * (HEIGHT_STEP_MM / 40.0)   # ~1 at 40 mm
    return torch.cat([(rgb - 0.5) / 0.25, h], 1)


def yaw_from_vec(v):
    """(cos 2a, sin 2a) -> a in [-pi/2, pi/2)."""
    return np.arctan2(v[..., 1], v[..., 0]) / 2
