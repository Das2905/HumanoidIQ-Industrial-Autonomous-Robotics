"""Defect inspection from the wrist camera (phase 5, Sim-trained).

While the gripper waits above the part for the second look, the wrist camera sees the whole part from about 14 cm
(sim/pick_place.py look_pose). InspectNet classifies a crop around the refined part centre:

  ok, broken_tooth, open_shield, short, missing_hole, corrosion        (sim/defects.py LABELS)

Input: a 384 x 384 px window of the wrist image (about 110 mm at 14 cm, so the 90 mm shaft fits), averaged 2 x 2 to
192 x 192: colour (3) and height above the belt (1, from depth). The decision is "defective" when
p(ok) < 1 - threshold; the threshold is chosen on the validation set (tools/train_inspect.py) and stored with the model.
"""
import os
import numpy as np
import torch
import torch.nn as nn

from cad import params as P
from perception.net import block, to_tensor
from sim.defects import LABELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = 384                              # px of the wrist image
SIZE = 192                             # network input
HEIGHT_STEP = 0.00025                  # m per height count (as PartNet)


def wrist_crop(cam, d, rgb, pts, centre):
    """Crop of the wrist image around a world point (the part centre): uint8 colour SIZE x SIZE x 3 and height
    SIZE x SIZE, both zero where the window leaves the image. `pts` are the image's world points (cam.points)."""
    uv, _ = cam.project(d, centre)
    u0, v0 = int(round(uv[0])) - WIN // 2, int(round(uv[1])) - WIN // 2
    H, W = rgb.shape[:2]
    c_rgb = np.zeros((WIN, WIN, 3), np.float32); c_h = np.zeros((WIN, WIN), np.float32)
    a0, a1, b0, b1 = max(v0, 0), min(v0 + WIN, H), max(u0, 0), min(u0 + WIN, W)
    if a1 > a0 and b1 > b0:
        c_rgb[a0 - v0:a1 - v0, b0 - u0:b1 - u0] = rgb[a0:a1, b0:b1]
        c_h[a0 - v0:a1 - v0, b0 - u0:b1 - u0] = pts[a0:a1, b0:b1, 2] - P.SURFACE_Z
    s = SIZE
    rgb_n = c_rgb.reshape(s, 2, s, 2, 3).mean((1, 3)).round().astype(np.uint8)
    h_n = c_h.reshape(s, 2, s, 2).mean((1, 3))
    return rgb_n, np.clip(np.round(h_n / HEIGHT_STEP), 0, 255).astype(np.uint8)


class InspectNet(nn.Module):
    """Plain CNN classifier, about 1.6 M parameters: 192 -> 6 x 6 features -> global average -> 6 classes."""

    def __init__(self, n_classes=len(LABELS)):
        super().__init__()
        self.f = nn.Sequential(block(4, 32, 2), block(32, 32),                 # 96
                               block(32, 64, 2), block(64, 64),                # 48
                               block(64, 128, 2), block(128, 128),             # 24
                               block(128, 192, 2), block(192, 192),            # 12
                               block(192, 256, 2), block(256, 256))            # 6
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3)))


class Inspector:
    """Loads models/inspectnet.pt; `inspect` returns the label, p(defective) and the decision."""

    def __init__(self, weights=os.path.join(ROOT, "models", "inspectnet.pt")):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.labels = ck["labels"]; self.threshold = ck["threshold"]
        self.model = InspectNet(len(self.labels)); self.model.load_state_dict(ck["state"]); self.model.eval()

    def classify(self, rgb_n, h_n):
        with torch.no_grad():
            p = torch.softmax(self.model(to_tensor(rgb_n[None], h_n[None])), 1)[0].numpy()
        p_def = 1.0 - float(p[self.labels.index("ok")])
        q = p.copy(); q[self.labels.index("ok")] = -1.0
        label = "ok" if p_def < self.threshold else self.labels[int(np.argmax(q))]   # defective: the likeliest defect
        return dict(label=label, p_defect=p_def, defective=p_def >= self.threshold, probs=p)

    def inspect(self, cell, rng, est, last):
        """`last`: the wrist capture of the second look (rgb, world points), `est`: the refined estimate."""
        rgb, pts, cam = last
        rgb_n, h_n = wrist_crop(cam, cell.d, rgb, pts, np.asarray(est["pos"], float))
        return self.classify(rgb_n, h_n)
