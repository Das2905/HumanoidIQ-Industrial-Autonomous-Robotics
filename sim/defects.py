"""Defective parts for the inspection phase (phase 5).

Each part body in the scene carries, besides its normal mesh, a hidden defect mesh (cad/build.py) and a few hidden
corrosion patches. `apply` shows one defect on a part (and, for the short shaft and bolt, shrinks the contact shapes
to match); `clear` restores every part. Only the look and the contact shapes change: the mass stays that of the good
part (a few grams at most, which the grip does not notice).

Defects (cad/params.py DEFECTS):
  gear     broken_tooth  one tooth broken off at the root
  bearing  open_shield   top shield missing, balls visible
  shaft    short         80 mm instead of 90 mm
  bolt     short         M10 x 40 instead of M10 x 50
  housing  missing_hole  one mounting hole not drilled
  any      corrosion     1-3 rust patches, 4-10 mm, on the top
"""
import numpy as np

from cad import params as P
from sim.scene import N_RUST

D = P.DEFECTS
LABELS = ["ok", "broken_tooth", "open_shield", "short", "missing_hole", "corrosion"]   # inspection classes


def draw(rng, name, rate=D["rate"]):
    """A defect for one part: 'ok' with probability 1 - rate, else one of the part's defects (equally likely)."""
    if rng.random() >= rate:
        return "ok"
    return str(rng.choice(D["types"][name]))


class Defects:
    def __init__(self, m):
        self.m = m
        g = lambda n: m.geom(n).id                                          # noqa: E731
        self.vis = {n: g(f"{n}_vis") for n in P.COMPONENTS}
        self.dvis = {n: g(f"{n}_defect_vis") for n in P.COMPONENTS}
        self.rust = {n: [g(f"{n}_rust{k}") for k in range(N_RUST)] for n in P.COMPONENTS}
        for n in P.COMPONENTS:                                              # patches move per part: MuJoCo must not
            m.geom_sameframe[self.rust[n]] = 0                              # treat them as sitting at the body origin
        self.alpha = {n: float(m.geom_rgba[self.vis[n], 3]) for n in P.COMPONENTS}
        self.col = {k: g(k) for k in ("shaft_col", "bolt_shank_col", "bolt_head_col")}
        self.size0 = {k: m.geom_size[i].copy() for k, i in self.col.items()}
        self.pos0 = {k: m.geom_pos[i].copy() for k, i in self.col.items()}
        self.state = {n: "ok" for n in P.COMPONENTS}

    def clear(self, name=None):
        m = self.m
        for n in ([name] if name else P.COMPONENTS):
            m.geom_rgba[self.vis[n], 3] = self.alpha[n]
            m.geom_rgba[self.dvis[n], 3] = 0.0
            for r in self.rust[n]:
                m.geom_rgba[r, 3] = 0.0
            self.state[n] = "ok"
        if name in (None, "shaft", "bolt"):
            for k, i in self.col.items():
                if name is None or k.startswith(name):
                    m.geom_size[i] = self.size0[k]; m.geom_pos[i] = self.pos0[k]

    def apply(self, name, defect, rng):
        """Show `defect` on part `name` (call before the part is placed on the belt)."""
        self.clear(name)
        self.state[name] = defect
        m = self.m
        if defect == "ok":
            return
        if defect == "corrosion":
            for r, (pos, rad) in zip(self.rust[name], self._patches(name, rng)):
                m.geom_pos[r] = pos
                m.geom_size[r] = [rad, rad * rng.uniform(0.6, 1.0), 0.0004]
                k = rng.uniform(0.6, 1.0)                                    # light to dark rust
                m.geom_rgba[r] = [0.48 * k, 0.24 * k, 0.09 * k, 1.0]
            return
        m.geom_rgba[self.vis[name], 3] = 0.0
        m.geom_rgba[self.dvis[name], 3] = self.alpha[name]
        if defect == "short" and name == "shaft":
            m.geom_size[self.col["shaft_col"]][1] = D["short_shaft"] / 2000
        elif defect == "short" and name == "bolt":
            b = P.BOLT; L = D["short_bolt"]; total = b["head_h"] + L
            sh, hd = self.col["bolt_shank_col"], self.col["bolt_head_col"]
            m.geom_size[sh][1] = L / 2000
            m.geom_pos[sh][0] = (-total / 2 + b["head_h"] + L / 2) / 1000
            m.geom_pos[hd][0] = (-total / 2 + b["head_h"] / 2) / 1000

    def _patches(self, name, rng):
        """1-3 corrosion patches on the part's top, as (centre in the part frame, radius), metres."""
        n = int(rng.integers(1, N_RUST + 1))
        out = []
        for _ in range(200):
            if len(out) == n:
                break
            rad = rng.uniform(*D["corrosion_d"]) / 2000
            if name == "gear":                                              # on the web between bore and tooth roots
                g = P.GEAR; r = rng.uniform(g["bore"] / 2 + 1, g["module"] * (g["teeth"] / 2 - 1.25)) / 1000
                a = rng.uniform(0, 2 * np.pi); rad = min(rad, 0.004)
                pos = [r * np.cos(a), r * np.sin(a), g["width"] / 2000]
            elif name == "bearing":                                         # outer ring and shield
                b = P.BEARING; r = rng.uniform(b["id"] / 2 + 6, b["od"] / 2 - 1.5) / 1000
                a = rng.uniform(0, 2 * np.pi); rad = min(rad, 0.004)
                pos = [r * np.cos(a), r * np.sin(a), b["width"] / 2000 - 0.0003]
            elif name in ("shaft", "bolt"):                                 # along the top line of the cylinder
                if name == "shaft":
                    half = (D["short_shaft"] if self.state[name] == "short" else P.SHAFT["length"]) / 2000
                    lo, hi, R = -half + 0.004, half - 0.004, P.SHAFT["d"] / 2000
                else:
                    b = P.BOLT; total = (b["head_h"] + b["length"]) / 1000
                    lo, hi, R = -total / 2 + b["head_h"] / 1000 + 0.004, total / 2 - 0.004, b["d"] / 2000
                rad = min(rad, 0.6 * R)
                pos = [rng.uniform(lo, hi), 0.0, R - 0.0002]
            else:                                                           # housing top, clear of the bore and holes
                x, y, z = (v / 2000 for v in P.HOUSING["size"])
                px, py = rng.uniform(-x + rad, x - rad), rng.uniform(-y + rad, y - rad)
                if np.hypot(px, py) < P.HOUSING["bore"] / 2000 + rad or np.hypot(abs(px) - (x - 0.008), py) < 0.0033 + rad:
                    continue
                pos = [px, py, z]
            if all(np.hypot(pos[0] - q[0], pos[1] - q[1]) > rad + qr for q, qr in out):
                out.append((pos, rad))
        return out
