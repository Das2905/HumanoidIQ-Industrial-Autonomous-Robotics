"""2D manufacturing drawings of the gripper, generated from the CAD (cad/gripper.py).

Views are hidden-line projections of the CAD solids (OpenCASCADE HLR through build123d), arranged in first-angle
projection (ISO 128-30, ISO 5456-2). Dimensions are placed from the same parameters the CAD uses, so a drawing cannot
drift from the model. Title blocks follow ISO 7200 in content (not in exact layout).

    uv run python tools/drawings.py      -> docs/drawings/HIQ-G-0xx.pdf (one per part), docs/drawings/gripper_drawings.pdf
"""
import copy, datetime, json, math, os, sys, warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from cad import gripper as GR  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools"))
import bom  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
OUT = os.path.join(ROOT, "docs", "drawings")
G, R, D = P.GRIPPER, P.RAIL, P.DRIVE
SHEETS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0)}
PT = 72 / 25.4                                               # points per mm
LW_VIS, LW_HID, LW_THIN = 0.35 * PT, 0.18 * PT, 0.13 * PT
FS = 7.0
DATE = datetime.date(2026, 12, 13).isoformat()


def v3(t):
    return np.asarray(t, dtype=float)


class View:
    """An orthographic view: forward direction f (from the eye to the part), paper up u, placed at paper point o."""
    def __init__(self, f, u, o, scale, centre):
        self.f, self.u = v3(f), v3(u)
        self.r = np.cross(self.f, self.u)
        self.o, self.s, self.c = v3(o), scale, v3(centre)

    def p(self, pt):
        d = v3(pt) - self.c
        return self.o + self.s * np.array([d @ self.r, d @ self.u])


def first_angle(f, u, o_front, scale, centre, gap, size3):
    """Front view plus the view from above (placed below) and the view from the left (placed to the right)."""
    f, u = v3(f), v3(u); r = np.cross(f, u)
    ext = lambda axis: abs(v3(size3) @ axis)  # noqa: E731
    front = View(f, u, o_front, scale, centre)
    below = View(-u, f, (o_front[0], o_front[1] - scale * (ext(u) + ext(f)) / 2 - gap), scale, centre)
    right = View(r, u, (o_front[0] + scale * (ext(r) + ext(f)) / 2 + gap, o_front[1]), scale, centre)
    return {"F": front, "T": below, "L": right}


def edges_2d(shape, view):
    c = view.c
    vis, hid = shape.project_to_viewport(tuple(c - 1000 * view.f), tuple(view.u), tuple(c))
    out = []
    for kind, edges in (("v", vis), ("h", hid)):
        for e in edges:
            n = 2 if e.geom_type.name == "LINE" else max(36, int(e.length * view.s / 1.0))
            pts = np.array([[q.X, q.Y] for q in e.positions(np.linspace(0, 1, n))])
            out.append((kind, view.o + view.s * pts))
    return out


class Sheet:
    def __init__(self, size="A3"):
        self.W, self.H = SHEETS[size]
        self.size = size
        self.fig = plt.figure(figsize=(self.W / 25.4, self.H / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, self.W); self.ax.set_ylim(0, self.H); self.ax.set_aspect("equal"); self.ax.axis("off")
        self.ax.add_patch(Rectangle((20, 10), self.W - 30, self.H - 20, fill=False, lw=0.5 * PT))

    # ---------------------------------------------------------------- geometry
    def shape(self, shape, view, hidden=True):
        for kind, pts in edges_2d(shape, view):
            if kind == "v":
                self.ax.plot(pts[:, 0], pts[:, 1], "k-", lw=LW_VIS, solid_capstyle="round")
            elif hidden:
                self.ax.plot(pts[:, 0], pts[:, 1], "k", lw=LW_HID, dashes=(3, 1.5))

    def line(self, view, a, b, style="thin"):
        p, q = view.p(a), view.p(b)
        kw = dict(lw=LW_THIN, color="k")
        if style == "centre":
            kw["dashes"] = (8, 1.5, 1.5, 1.5)
        self.ax.plot([p[0], q[0]], [p[1], q[1]], **kw)

    def centre_cross(self, view, c, r):
        p = view.p(c); e = view.s * r + 1.5
        for d in ((e, 0), (0, e)):
            self.ax.plot([p[0] - d[0], p[0] + d[0]], [p[1] - d[1], p[1] + d[1]], color="k", lw=LW_THIN,
                         dashes=(6, 1, 1, 1))

    def pcd(self, view, c, r):
        p = view.p(c)
        self.ax.add_patch(Circle(p, view.s * r, fill=False, lw=LW_THIN, ls=(0, (8, 1.5, 1.5, 1.5))))

    # ---------------------------------------------------------------- annotation
    def text(self, x, y, s, size=FS, **kw):
        self.ax.text(x, y, s, fontsize=size, family="DejaVu Sans", **kw)

    def dim(self, kind, view, a, b, off, text=None, decimals=1):
        """Linear dimension between model points a and b, horizontal ('h') or vertical ('v') on the paper.
        off: distance in paper mm from the outermost point (positive: above / right, negative: below / left)."""
        pa, pb = view.p(a), view.p(b)
        i = 0 if kind == "h" else 1                          # measured paper axis
        j = 1 - i
        val = abs(pa[i] - pb[i]) / view.s
        if text is None:
            text = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
        base = (max(pa[j], pb[j]) + off) if off > 0 else (min(pa[j], pb[j]) + off)
        sgn = 1 if off > 0 else -1
        for pt in (pa, pb):                                  # extension lines, 1 mm gap, 2 mm overshoot
            s0, s1 = pt[j] + sgn * 1.0, base + sgn * 2.0
            xs, ys = ((pt[i], pt[i]), (s0, s1)) if kind == "h" else ((s0, s1), (pt[i], pt[i]))
            self.ax.plot(xs, ys, color="k", lw=LW_THIN)
        p1 = [0, 0]; p2 = [0, 0]
        p1[i], p1[j] = pa[i], base; p2[i], p2[j] = pb[i], base
        self.ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<|-|>,head_length=0.5,head_width=0.18",
                                                                lw=LW_THIN, color="k", shrinkA=0, shrinkB=0))
        mid = (pa[i] + pb[i]) / 2
        if kind == "h":
            self.text(mid, base + 0.8, text, ha="center", va="bottom")
        else:
            self.text(base - 0.8, mid, text, ha="center", va="bottom", rotation=90)

    def note(self, view, pt, text, dx=0.0, dy=0.0, to=None):
        """Leader from a model point to a text, offset by (dx, dy) or placed at the paper point `to`."""
        p = view.p(pt)
        q = to if to is not None else (p[0] + dx, p[1] + dy)
        dx = 1.0 if to is not None else dx                  # placed texts start at `to`
        self.ax.annotate(text, xy=p, xytext=q, fontsize=FS, family="DejaVu Sans",
                         ha="left" if dx >= 0 else "right", va="center",
                         arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.15", lw=LW_THIN, color="k",
                                         shrinkA=1, shrinkB=0))

    def label(self, view, text, dy):
        self.text(view.o[0], view.o[1] + dy, text, size=FS + 1, ha="center", weight="bold")

    def table(self, x, y, head, rows, widths, size=FS - 0.5, row_h=4.2):
        def row(yy, cells, bold=False):
            xx = x
            for c, w in zip(cells, widths):
                self.ax.add_patch(Rectangle((xx, yy - row_h), w, row_h, fill=False, lw=LW_THIN))
                self.text(xx + 1, yy - row_h / 2, str(c), size=size, va="center", weight="bold" if bold else None)
                xx += w
        row(y, head, True)
        for k, r in enumerate(rows):
            row(y - (k + 1) * row_h, r)
        return y - (len(rows) + 1) * row_h

    def notes(self, x, y, lines):
        self.text(x, y, "Notes", size=FS + 1, weight="bold")
        for k, s in enumerate(lines):
            self.text(x, y - 4.5 * (k + 1), f"{k + 1}. {s}")

    def title_block(self, title, number, material, mass_g, scale, sheet="1/1", extra=""):
        w, h = 180.0, 36.0
        x0, y0 = self.W - 10 - w, 10.0
        a = self.ax
        a.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=0.5 * PT))
        cells = [  # (x, y, w, h, label, value, value size)
            (0, 24, 110, 12, "Title", title, 10), (110, 24, 70, 12, "Part number", number, 10),
            (0, 12, 70, 12, "Material", material, 7.5), (70, 12, 40, 12, "Mass", f"{mass_g:.1f} g" if mass_g else "-", 8),
            (110, 12, 35, 12, "Scale", scale, 8), (145, 12, 35, 12, "Sheet", f"{self.size}  {sheet}", 8),
            (0, 0, 70, 12, "General tolerances", "ISO 2768-mK", 8),
            (70, 0, 40, 12, "Surface / edges", "Ra 3.2  ISO 13715 -0.3", 6),
            (110, 0, 35, 12, "Drawn / date", f"S. Das  {DATE}", 6), (145, 0, 35, 12, "Project", "HumanoidIQ", 8),
        ]
        for cx, cy, cw, ch, lab, val, vs in cells:
            a.add_patch(Rectangle((x0 + cx, y0 + cy), cw, ch, fill=False, lw=LW_THIN))
            self.text(x0 + cx + 1, y0 + cy + ch - 2.5, lab, size=5)
            self.text(x0 + cx + 1.5, y0 + cy + 3.5, val, size=vs)
        self.projection_symbol(x0 - 22, y0 + 4)
        if extra:
            self.text(x0, y0 + h + 3, extra, size=FS - 1)

    def projection_symbol(self, x, y):
        """First-angle symbol (ISO 5456-2): truncated cone side view on the left, end view on the right."""
        a = self.ax
        a.plot([x, x + 10, x + 10, x, x], [y + 2.5, y, y + 10, y + 7.5, y + 2.5], "k-", lw=LW_THIN * 2)
        a.add_patch(Circle((x + 17, y + 5), 5, fill=False, lw=LW_THIN * 2))
        a.add_patch(Circle((x + 17, y + 5), 2.5, fill=False, lw=LW_THIN * 2))
        self.text(x, y - 3, "first angle", size=5)

    def save(self, pdf, name):
        os.makedirs(OUT, exist_ok=True)
        self.fig.savefig(os.path.join(OUT, f"{name}.pdf"))
        pdf.savefig(self.fig)
        plt.close(self.fig)


def mass_of(part):
    with open(os.path.join(ROOT, "cad", "mass_properties.json")) as f:
        mp = json.load(f)
    for grp in ("static", "jaw_left"):
        for p in mp[grp]["parts"]:
            if p["part"] == part:
                return p["mass_kg"] * 1000
    return None


def bbox(shape):
    b = shape.bounding_box()
    lo, hi = v3((b.min.X, b.min.Y, b.min.Z)), v3((b.max.X, b.max.Y, b.max.Z))
    return lo, hi, (lo + hi) / 2, hi - lo


# =================================================================== part drawings
def flange(pdf):
    s = Sheet("A3"); part = GR.flange(); lo, hi, c, size = bbox(part); k = 2.0
    vF = View((-1, 0, 0), (0, 0, 1), (140, 170), k, c)
    vL = View((0, 1, 0), (0, 0, 1), (240, 170), k, c)
    s.shape(part, vF); s.shape(part, vL)
    s.centre_cross(vF, (8, 0, 0), 23); s.pcd(vF, (8, 0, 0), G["flange_pcd"] / 2)
    s.line(vL, (-2, 0, 0), (10, 0, 0), "centre")
    s.dim("h", vF, (8, -23, 0), (8, 23, 0), -54, "Ø46")
    s.dim("h", vL, (0, 0, -23), (8, 0, -23), -8, "8")
    r = G["flange_pcd"] / 2 / math.sqrt(2)
    s.note(vF, (8, 0, 7), "Ø14 THRU", to=(185, 262))
    s.note(vF, (8, -r, r), f"4x Ø{G['flange_bolt_d']} THRU on PCD {G['flange_pcd']:.0f}, at 45° (A)", to=(40, 262))
    s.note(vF, (8, *GR.HOUSING_SCREWS[0]), "4x M3-6H depth 6, housing side (B)", to=(200, 92))
    for y, z in GR.HOUSING_SCREWS:
        s.centre_cross(vF, (8, y, z), 1.5)
    s.label(vF, "front (seen from the housing side)", 60); s.label(vL, "left", 60)
    rows = [[f"A{i + 1}", "Ø3.4 THRU", f"{18 * math.cos(math.radians(45 + 90 * i)):+.2f}",
             f"{18 * math.sin(math.radians(45 + 90 * i)):+.2f}"] for i in range(4)]
    rows += [[f"B{i + 1}", "M3-6H ↧6", f"{y:+.2f}", f"{z:+.2f}"] for i, (y, z) in enumerate(GR.HOUSING_SCREWS)]
    s.table(300, 250, ["hole", "size", "y", "z"], rows, [12, 24, 16, 16])
    s.notes(30, 70, ["Hole positions from the flange axis; y right, z up in the front view.",
                     "Wrist interface (A) ASSUMED: check against the Unitree G1 wrist drawing before manufacture.",
                     "Anodise clear, 10 µm."])
    s.title_block("Adapter flange", "HIQ-G-001", "EN AW-6082 T6", mass_of("flange"), "2:1")
    s.save(pdf, "HIQ-G-001_flange")


def housing(pdf):
    s = Sheet("A3"); part = GR.housing(); lo, hi, c, size = bbox(part); k = 2.0
    V = first_angle((-1, 0, 0), (0, 0, 1), (175, 205), k, c, 22, size)
    for v in V.values():
        s.shape(part, v)
    F, T, L = V["F"], V["T"], V["L"]
    X0, X1, HW, zb, zt = GR.X0_HOUSING, GR.X1_HOUSING, GR.HALF_W, GR.Z_BOT, GR.Z_TOP
    s.dim("h", F, (X1, -HW, zb), (X1, HW, zb), -10)
    s.dim("v", F, (X1, HW, zb), (X1, HW, zt), 10)
    s.dim("h", F, (X1, -42, 21), (X1, 42, 21), 16)
    s.dim("v", F, (X1, -HW, zb), (X1, -HW, 11), -10)
    s.dim("v", F, (X1, -HW, 11), (X1, -HW, 21), -10)
    s.dim("h", F, (X1, GR.RAIL_HOLES[0], 0), (X1, GR.RAIL_HOLES[-1], 0), -18 - k * 28,
          f"{len(GR.RAIL_HOLES) - 1} x 20 = {GR.RAIL_HOLES[-1] - GR.RAIL_HOLES[0]:.0f}")
    s.note(F, (X1, GR.RAIL_HOLES[1], 1.7), f"{len(GR.RAIL_HOLES)}x Ø3.4 THRU (C), M3 nuts inside", to=(45, 279))
    gy = D["gear_width"] / 2 + 1
    s.note(F, (X1, gy, 18), f"notch {2 * gy:.0f} wide, {zt - (D['screw_z'] - 9.5):.1f} deep (gear clearance)", 70, 34)
    s.dim("v", T, (X0, -HW, zt), (X1, -HW, zt), -10)
    s.dim("h", L, (X0, -HW, zb), (X1, -HW, zb), -10)
    s.dim("h", L, (X0, -HW, zt), (X0 + G["wall"], -HW, zt), 6)
    s.note(T, (X0 + 1.5, 20, zt), "wall 3 typ., floor 3", to=(150, 95))
    s.label(F, "front (seen from the jaws)", k * size[2] / 2 + 20)
    s.label(L, "left", k * size[2] / 2 + 20)
    s.label(T, "from above", -k * size[0] / 2 - 9)
    rows = []
    for i, (y, z) in enumerate(GR.HOUSING_SCREWS):
        rows.append([f"A{i + 1}", "back wall", "Ø3.4 THRU", "-", f"{y:+.2f}", f"{z:+.2f}"])
    rows.append(["B", "back wall", "Ø14 THRU", "-", "0", "0"])
    for i, y in enumerate(GR.RAIL_HOLES):
        rows.append([f"C{i + 1}", "front wall", "Ø3.4 THRU", "-", f"{y:+.1f}", "0"])
    for i, (x, y) in enumerate(GR.COVER_HOLES):
        rows.append([f"D{i + 1}", "top face", "M2-6H ↧6", f"{x - X0:.1f}", f"{y:+.1f}", "-"])
    for i, (x, z) in enumerate(GR.BLOCK_HOLES):
        rows.append([f"E{i + 1}", "both side walls", "Ø2.9 THRU", f"{x - X0:.1f}", "-", f"{z:+.1f}"])
    for i, x in enumerate(GR.PLATE_FLOOR_HOLES):
        rows.append([f"F{i + 1}", "floor", "Ø3.4 THRU", f"{x - X0:.1f}", f"{sum(GR.PLATE_Y) / 2:+.1f}", "-"])
    s.table(318, 134, ["hole", "face", "size", "x", "y", "z"], rows, [9, 23, 19, 12, 14, 13], size=5.5, row_h=4.0)
    s.notes(28, 40, ["Hole table: x from the back face, y and z from the gripper axis (flange centre).",
                     f"Tongue slot y ±42, z 11 to 21; gear notch and motor-gear pocket {2 * gy:.0f} wide.",
                     "Machined from solid; inside corners R1 max.", "Anodise clear, 10 µm."])
    s.title_block("Housing", "HIQ-G-002", "EN AW-6082 T6", mass_of("housing"), "2:1")
    s.save(pdf, "HIQ-G-002_housing")


def cover(pdf):
    s = Sheet("A4"); part = GR.cover(); lo, hi, c, size = bbox(part); k = 1.0
    V = first_angle((0, 0, -1), (-1, 0, 0), (120, 140), k, c, 18, size)
    s.shape(part, V["F"]); s.shape(part, V["T"])
    F, T = V["F"], V["T"]
    X0, X1, HW = GR.X0_HOUSING, GR.X1_HOUSING, GR.HALF_W
    s.dim("h", F, (X1, -HW, 28), (X1, HW, 28), -8)
    s.dim("v", F, (X0, HW, 28), (X1, HW, 28), 8)
    s.dim("h", F, (X0, -65.5, 28), (X0, 65.5, 28), 8)
    s.dim("v", F, (9.5, -HW, 28), (43.5, -HW, 28), -8)
    s.note(F, (9.5, 65.5, 28), "4x Ø2.4 THRU", 20, 12)
    bs = P.WRIST_CAM["bracket_screws"]
    for x, y in bs:
        s.centre_cross(F, (x, y, 28), 1.5)
    s.note(F, (bs[0][0], bs[0][1], 28), "2x M3-6H THRU (bracket)", to=(205, 118))
    s.dim("v", T, (X1, HW, GR.Z_TOP), (X1, HW, 28), 8)
    s.label(F, "from above", 30); s.label(T, "front", -12)
    s.notes(30, 70, ["Anodise clear, 10 µm.", "Fixed with 4 x M2 x 6 ISO 14583 into the housing corners.",
                     f"M3 holes for the camera bracket HIQ-G-012: {bs[0][0] - X0:.0f} from the back edge, "
                     f"±{abs(bs[0][1]):.0f} from the centre line.",
                     "Camera bracket: 2 x M3 x 6 ISO 4762 into the tapped holes, 0.5 N*m, thread locker."])
    s.title_block("Cover", "HIQ-G-003", "EN AW-6082 T6", mass_of("cover"), "1:1")
    s.save(pdf, "HIQ-G-003_cover")


def bearing_block(pdf):
    s = Sheet("A3"); part = GR.bearing_block(1); lo, hi, c, size = bbox(part); k = 4.0
    V = first_angle((0, 1, 0), (0, 0, 1), (100, 205), k, c, 22, size)
    for v in V.values():
        s.shape(part, v)
    F, T, L = V["F"], V["T"], V["L"]
    x0, x1, y0, y1, z0, z1 = GR.BLOCK_X0, GR.X1_HOUSING - G["wall"], 45.0, GR.HALF_W - G["wall"], 6.0, GR.Z_TOP
    sx, sz = D["screw_x"], D["screw_z"]
    s.centre_cross(F, (sx, y0, sz), 5)
    s.dim("h", F, (x0, y0, z0), (x1, y0, z0), -8)
    s.dim("v", F, (x1, y0, z0), (x1, y0, z1), 8)
    s.dim("h", F, (x0, y0, z1), (sx, y0, z1), 7)
    s.dim("v", F, (x0, y0, z0), (x0, y0, sz), -8)
    s.note(F, (sx + 3.6, y0, sz + 3.6), "Ø10 H7 depth 4 (MR105 seat)", to=(150, 272))
    s.note(F, (sx - 2.2, y0, sz - 2.2), "Ø6 THRU", to=(30, 140))
    s.dim("h", L, (x0, y0, z0), (x0, y1, z0), -8)
    s.note(T, (GR.BLOCK_HOLES[0][0], y1, z1), "2x M2.5-6H depth 8 in end face (hole table)", to=(150, 120))
    s.label(F, "front (seen from the screw)", 56); s.label(L, "left", 56); s.label(T, "from above", -50)
    rows = [[f"A{i + 1}", "M2.5-6H ↧8", f"{x - x0:.1f}", f"{z - z0:.1f}"] for i, (x, z) in enumerate(GR.BLOCK_HOLES)]
    s.table(300, 270, ["hole", "size", "x", "z"], rows, [12, 24, 14, 14])
    s.notes(250, 200, ["L block shown; R block (HIQ-G-004R) is the mirror image.",
                       "Hole table: from the lower inner corner of the end face.", "Anodise clear, 10 µm."])
    s.title_block("Bearing block", "HIQ-G-004", "EN AW-6082 T6", mass_of("bearing_block_l"), "4:1")
    s.save(pdf, "HIQ-G-004_bearing_block")


def lead_screw(pdf):
    s = Sheet("A4"); part = GR.lead_screw(); lo, hi, c, size = bbox(part); k = 2.0
    vF = View((0, 0, -1), (1, 0, 0), (148, 125), k, c)
    s.shape(part, vF, hidden=False)
    sx, sz = D["screw_x"], D["screw_z"]; L = D["screw_len"]; seat = GR.SEAT
    s.line(vF, (sx, -L / 2 - 12, sz), (sx, L / 2 + 12, sz), "centre")
    for sgn in (1, -1):                                        # thread minor diameter, thin (ISO 6410)
        y0, y1 = sorted((sgn * seat, sgn * L / 2))
        for dz in (D["screw_d3"] / 2, -D["screw_d3"] / 2):
            s.line(vF, (sx + dz, y0, sz), (sx + dz, y1, sz))
    s.dim("h", vF, (sx, -L / 2 - 8, sz), (sx, L / 2 + 8, sz), -18)
    s.dim("h", vF, (sx + 4, seat, sz), (sx + 4, L / 2, sz), 8)
    s.dim("h", vF, (sx + 4, -L / 2, sz), (sx + 4, -seat, sz), 8)
    s.dim("h", vF, (sx + 4.5, -seat, sz), (sx + 4.5, seat, sz), 16)
    s.dim("h", vF, (sx + 2.5, L / 2, sz), (sx + 2.5, L / 2 + 8, sz), 14)
    s.dim("h", vF, (sx + 2.5, -L / 2 - 8, sz), (sx + 2.5, -L / 2, sz), 14)
    s.note(vF, (sx + 4, 25, sz), "Tr8x1.5 (RH)", -10, 30)
    s.note(vF, (sx + 4, -25, sz), "Tr8x1.5-LH", 10, 30)
    s.note(vF, (sx - 4.5, 0, sz), "Ø9, straight knurl RAA 0.5 DIN 82", 25, -30)
    s.note(vF, (sx - 2.5, L / 2 + 4, sz), "Ø5 k5 (MR105 seat)", 12, -28)
    s.note(vF, (sx - 2.5, -L / 2 - 4, sz), "Ø5 k5", 20, -28)
    s.notes(30, 70, ["RH thread on the motor side (+y), LH on the other: one screw drives both jaws symmetrically.",
                     "Thread ends chamfered 45° to the minor diameter; journal shoulders R0.2 max.",
                     "Gear HIQ-G-006 pressed on the knurl, centred within ±0.1.",
                     "Thread per ISO 2904, tolerance class 7e."])
    s.title_block("Lead screw Tr8x1.5 RH/LH", "HIQ-G-005", "1.4305", mass_of("lead_screw"), "2:1")
    s.save(pdf, "HIQ-G-005_lead_screw")


def gear(pdf):
    s = Sheet("A3"); part = GR.gear(D["screw_x"]); lo, hi, c, size = bbox(part); k = 5.0
    vF = View((0, 1, 0), (0, 0, 1), (120, 175), k, c)
    vL = View((1, 0, 0), (0, 0, 1), (215, 175), k, c)
    sx, sz = D["screw_x"], D["screw_z"]; m, z, b = D["gear_module"], D["gear_teeth"], D["gear_width"]
    simple = GR.cyl_y(m * (z + 2) / 2, -b / 2, b / 2, sx, sz) - GR.cyl_y(GR.GEAR_BORE_D / 2, -b, b, sx, sz)
    s.shape(part, vF, hidden=False); s.shape(simple, vL)                 # side view simplified (ISO 2203)
    s.line(vL, (sx, -b / 2 - 2, sz + m * z / 2), (sx, b / 2 + 2, sz + m * z / 2), "centre")
    s.line(vL, (sx, -b / 2 - 2, sz - m * z / 2), (sx, b / 2 + 2, sz - m * z / 2), "centre")
    s.centre_cross(vF, (sx, 0, sz), m * (z + 2) / 2)
    s.pcd(vF, (sx, 0, sz), m * z / 2)
    s.dim("h", vF, (sx - 9, 0, sz), (sx + 9, 0, sz), -52, "Ø18")
    s.dim("h", vL, (sx, -b / 2, sz + 9), (sx, b / 2, sz + 9), 8, "5")
    s.note(vF, (sx + GR.GEAR_BORE_D / 2 * 0.7, 0, sz + GR.GEAR_BORE_D / 2 * 0.7), "Ø8.8 H8 (press fit on knurl)", to=(160, 262))
    da, df = m * (z + 2), m * (z - 2.5)
    s.table(290, 260, ["gear data", ""], [
        ["module m", f"{m}"], ["number of teeth z", f"{z}"], ["pressure angle", "20°"], ["profile shift x", "0"],
        ["pitch diameter d", f"{m * z:.2f}"], ["tip diameter da", f"{da:.2f} h11"], ["root diameter df", f"{df:.2f}"],
        ["face width b", f"{b:.1f}"], ["quality", "ISO 1328-1 class 10"], ["centre distance", f"{m * z:.2f} +0.05/0"],
        ["mating gear", "HIQ-G-006/007, z 34"]], [42, 32])
    s.notes(30, 80, ["HIQ-G-007 (motor gear): same, bore Ø3 D, 2.5 across the flat, press fit on the motor shaft.",
                     "Machined (hobbed) from POM-C rod; deburr teeth, no sharp tip edges."])
    s.label(vF, "front", 66); s.label(vL, "left (simplified)", 66)
    s.title_block("Spur gear m0.5 z34", "HIQ-G-006", "POM-C", mass_of("gear_screw"), "5:1")
    s.save(pdf, "HIQ-G-006_gear")


def jaw(pdf):
    s = Sheet("A3"); q = 0.0; part = GR.jaw(q, 1); lo, hi, c, size = bbox(part); k = 2.0
    V = first_angle((0, 0, -1), (0, 1, 0), (140, 205), k, c, 24, size)
    for v in V.values():
        s.shape(part, v)
    F, T, L = V["F"], V["T"], V["L"]
    xj, xt = P.jaw_face_x(), P.jaw_face_x() + G["finger_len"]
    yb = R["jaw_offset"] + R["carriage_l"]; yc = R["jaw_offset"] + R["carriage_l"] / 2
    pt, ft = G["pad_t"], G["finger_t"]
    s.dim("h", F, (xj, 0, 0), (xt, 0, 0), -10)
    s.dim("h", F, (xj, yb, 0), (xj + 6, yb, 0), 7)
    s.dim("v", F, (xj, 0, 0), (xj, yb, 0), -10)
    s.dim("v", F, (xt, pt, 0), (xt, pt + ft, 0), 10)
    s.dim("v", F, (xt, 0, 0), (xt, pt, 0), 22)
    s.dim("h", F, (xt - G["pad_len"], pt, 0), (xt, pt, 0), -18, f"{G['pad_len']:.0f} (pad)")
    s.note(F, (xj + 6.3, pt + ft + 0.3, 0), "R1", 18, 16)
    s.dim("v", T, (xt, 0, -G["finger_w"] / 2), (xt, 0, G["finger_w"] / 2), 10)
    s.dim("v", T, (xj, 0, 10.9), (xj, 0, 22), -10)
    hb, hc = R["hole_b"] / 2, R["hole_c"] / 2
    for yy in (yc - hc, yc + hc):
        for zz in (-hb, hb):
            s.centre_cross(L, (xj, yy, zz), 1.7)
    s.centre_cross(L, (xj, 5, 16), 1.9)
    s.line(L, (xj, -3, 0), (xj, yb + 3, 0), "centre")
    s.dim("h", L, (xj, yc - hc, -hb), (xj, yc - hc, hb), -(k * (yc - hc) + 8))
    s.dim("v", L, (xj, yc - hc, hb), (xj, yc + hc, hb), 18)
    s.dim("v", L, (xj, 0, -11), (xj, yc - hc, -11), -8)
    s.dim("v", L, (xj, 0, 16), (xj, 5, 16), 20)
    s.dim("h", L, (xj, yb, 0), (xj, yb, 16), 8)
    s.note(L, (xj, yc + hc, hb + 1.2), "4x Ø3.4 THRU (MGN9C pattern)", 30, 22)
    s.note(L, (xj, 5 + 1.3, 16 + 1.3), "Ø3.8 THRU (nut slider screw, 0.2 radial play)", 30, 12)
    s.label(F, "from above", k * size[1] / 2 + 22); s.label(L, "left (carriage face)", k * size[1] / 2 + 22)
    s.label(T, "front", -k * size[2] / 2 - 10)
    s.notes(250, 120, ["Left jaw shown; right jaw HIQ-G-008R is the mirror image.",
                       "Pad face (y = 0 in the views) flat within 0.05.", "Pad HIQ-G-010 bonded with cyanoacrylate.",
                       "Hard anodise 25 µm, except the carriage face.", "Inside corner finger/base R1 (FEA hot spot)."])
    s.title_block("Jaw (left)", "HIQ-G-008", "EN AW-7075 T6", mass_of("jaw"), "2:1")
    s.save(pdf, "HIQ-G-008_jaw")


def nut_slider(pdf):
    s = Sheet("A3"); q = 0.0; part = GR.nut_slider(q, 1); lo, hi, c, size = bbox(part); k = 5.0
    V = first_angle((0, 0, -1), (0, 1, 0), (150, 220), k, c, 26, size)
    for v in V.values():
        s.shape(part, v)
    F, T, L = V["F"], V["T"], V["L"]
    sx, sz = D["screw_x"], D["screw_z"]; xf = GR.X1_HOUSING - G["wall"] - 0.5; xj = P.jaw_face_x()
    nl = D["nut_len"]
    s.dim("h", F, (sx - 7, 0, 0), (xj, 0, 0), -10)
    s.dim("h", F, (sx - 7, nl, 0), (xf, nl, 0), 8)
    s.dim("v", F, (xj, 0, 0), (xj, nl, 0), 10)
    s.centre_cross(T, (sx, nl, sz), 4)
    s.dim("v", T, (sx - 7, nl, sz - 7), (sx - 7, nl, sz + 7), -10)
    s.dim("v", T, (xj, nl, 12), (xj, nl, 20), 10)
    s.dim("h", T, (sx - 7, nl, sz + 7), (sx, nl, sz + 7), 8)
    s.dim("v", T, (xj, nl, sz - 7), (xj, nl, 12), 24)
    s.note(T, (sx + 2.8, nl, sz - 2.8), "Tr8x1.5 (RH) THRU", 40, -30)
    s.note(F, (xj - 4, 5, 16), "M3-6H depth 8 in end face, centred (y 5, z 16)", 20, 40)
    s.label(F, "from above", k * size[1] / 2 + 20); s.label(L, "left", k * size[1] / 2 + 20)
    s.label(T, "front", -k * size[2] / 2 - 10)
    s.notes(250, 120, ["RH nut shown (motor side, +y); HIQ-G-009L: Tr8x1.5-LH, mirror image.",
                       "Thread per ISO 2904, nut tolerance 7H; break thread entry 0.5 x 45°.",
                       "Tongue faces parallel to the thread axis within 0.05."])
    s.title_block("Nut slider (RH)", "HIQ-G-009", "CuSn7Zn4Pb7-C", mass_of("nut_slider"), "5:1")
    s.save(pdf, "HIQ-G-009_nut_slider")


def motor_plate(pdf):
    s = Sheet("A3"); part = GR.motor_plate(); lo, hi, c, size = bbox(part); k = 2.0
    V = first_angle((0, 1, 0), (0, 0, 1), (110, 170), k, c, 22, size)
    s.shape(part, V["F"]); s.shape(part, V["L"])
    F, L = V["F"], V["L"]
    x0, x1 = GR.PLATE_X; y0, y1 = GR.PLATE_Y; zf = GR.Z_BOT + G["wall"]; zt = GR.Z_TOP - 0.5
    mx, mz = D["motor_x"], D["screw_z"]
    s.centre_cross(F, (mx, y0, mz), 4)
    s.dim("h", F, (x0, y0, zf), (x1, y0, zf), -8)
    s.dim("v", F, (x1, y0, zf), (x1, y0, zt), 8)
    s.dim("v", F, (x0, y0, zf), (x0, y0, mz), -8)
    s.dim("h", F, (x0, y0, zt), (mx, y0, zt), 7)
    s.dim("h", F, (mx - 6, y0, mz + 1.2), (mx + 6, y0, mz + 1.2), 6)
    s.note(F, (mx + 2.8, y0, mz + 2.8), "Ø8 THRU", to=(150, 262))
    s.note(F, (mx + 6, y0, mz + 1.2), "2x Ø2.4 THRU (gearhead face screws, ASSUMED)", to=(150, 250))
    s.dim("h", L, (x0, y0, zf), (x0, y1, zf), -8)
    s.label(F, "front (seen from the gears)", 60); s.label(L, "left", 60)
    s.notes(220, 120, [f"2x M3-6H depth 8 in the bottom face at x = {GR.PLATE_FLOOR_HOLES[0] - x0:.1f} and "
                      f"{GR.PLATE_FLOOR_HOLES[1] - x0:.1f} from the left edge, centred in the thickness.",
                      "Gearmotor: maxon DCX 16 L + GPX 16 A 3.9:1. Face hole pattern and shaft Ø3 ASSUMED: check on the maxon drawing.", "Anodise clear, 10 µm."])
    s.title_block("Motor plate", "HIQ-G-011", "EN AW-6082 T6", mass_of("motor_plate"), "2:1")
    s.save(pdf, "HIQ-G-011_motor_plate")


def camera_bracket(pdf):
    s = Sheet("A3"); part = GR.camera_bracket(); lo, hi, c, size = bbox(part); k = 2.0
    V = first_angle((0, 1, 0), (0, 0, 1), (110, 185), k, c, 24, size)
    for v in V.values():
        s.shape(part, v)
    F, T, L = V["F"], V["T"], V["L"]
    C = P.WRIST_CAM; t = C["bracket_t"]; bx0, bx1 = C["bracket_x"]
    x0, x1, y0, y1, z0, z1 = P.wrist_cam_box_mm(); zb = z0 - t; ux0, zt = x0 - t, z1 - 6
    zc = (z0 + z1) / 2 + C["back_m3"][1]
    s.dim("h", F, (bx0, y0, zb), (bx1, y0, zb), -8)
    s.dim("v", F, (bx0, y0, zb), (bx0, y0, z0), -8)
    s.dim("v", F, (bx0, y0, zb), (ux0, y0, zt), -20)
    s.dim("h", F, (bx0, y0, z0), (ux0, y0, zt), 8)
    s.dim("h", F, (ux0, y0, zt), (x0, y0, zt), 16)
    s.dim("h", F, (x0, y0, z0), (bx1, y0, z0), 8)
    s.dim("v", T, (bx1, y0, z0), (bx1, y1, z0), 8)
    for i, (x, y) in enumerate(C["bracket_screws"]):
        s.centre_cross(T, (x, y, z0), 1.7)
    for dy in (C["back_m3"][0] / 2, -C["back_m3"][0] / 2):
        s.centre_cross(L, (ux0, dy, zc), 1.7)
    s.note(T, (C["bracket_screws"][0][0], C["bracket_screws"][0][1], z0), "2x Ø3.4 THRU (A)", to=(30, 128))
    s.note(L, (ux0, C["back_m3"][0] / 2, zc), "2x Ø3.4 THRU (B)", to=(260, 250))
    s.label(F, "front (seen from the left of the gripper)", k * size[2] / 2 + 28)
    s.label(L, "from behind", k * size[2] / 2 + 28); s.label(T, "from above", -k * size[1] / 2 - 10)
    rows = [[f"A{i + 1}", "base", "Ø3.4 THRU", f"{x - bx0:.1f}", f"{y:+.1f}", "-"]
            for i, (x, y) in enumerate(C["bracket_screws"])]
    rows += [[f"B{i + 1}", "upright", "Ø3.4 THRU", "-", f"{dy:+.1f}", f"{zc - zb:.1f}"]
             for i, dy in enumerate((C["back_m3"][0] / 2, -C["back_m3"][0] / 2))]
    s.table(250, 200, ["hole", "face", "size", "x", "y", "z"], rows, [10, 16, 20, 12, 13, 13])
    s.notes(250, 160, ["Hole table: x from the back edge of the base, y from the centre line, z from the underside.",
                       "Holes B to suit the D405 back threads, 25 mm apart (ASSUMED): check on the Intel drawing.",
                       "Inside corner sharp: the camera seats against the base and the upright.",
                       "Base: 2 x M3 x 6 into the cover; upright: 2 x M3 x 5 into the camera.",
                       "Machined from solid; break outside edges 0.3.", "Anodise clear, 10 µm."])
    s.title_block("Camera bracket", "HIQ-G-012", "EN AW-6082 T6", mass_of("camera_bracket"), "2:1")
    s.save(pdf, "HIQ-G-012_camera_bracket")


# =================================================================== assembly
def assembly(pdf):
    from build123d import Compound
    opening = 40.0; q = opening / 2
    st = GR.static_parts()
    sx, mx, sz, b = D["screw_x"], D["motor_x"], D["screw_z"], D["gear_width"]
    tip = D["gear_module"] * (D["gear_teeth"] + 2) / 2
    for name, x in (("gear_screw", sx), ("gear_motor", mx)):          # gears simplified (ISO 2203): tip cylinders
        st[name] = GR.cyl_y(tip, -b / 2, b / 2, x, sz)
    moving = {}
    for side, tag in ((1, "_l"), (-1, "_r")):
        moving.update({k + tag: v for k, v in GR.moving_parts(q, side).items()})
    inside = {k: v for k, v in st.items() if k not in ("cover", "camera", "camera_bracket")}
    allp = {**inside, **moving}
    # a solid can belong to one Compound only (build123d re-parents children), so each view gets its own copies
    full = Compound(children=[copy.copy(v) for v in list(st.values()) + list(moving.values())])
    comp = Compound(children=[copy.copy(v) for v in allp.values()])
    lo, hi, c, size = bbox(full); k = 1.0
    s = Sheet("A3")
    vA = View((0, 0, -1), (-1, 0, 0), (155, 172), k, c)
    vB = View((0, 1, 0), (-1, 0, 0), (305, 172), k, c)
    s.shape(comp, vA, hidden=False)
    s.shape(full, vB, hidden=False)
    s.label(vA, "A: from above, cover (3), camera (27) and bracket (26) removed, jaws at 40 mm opening",
            size[0] / 2 + 38)
    s.label(vB, "B: left", size[0] / 2 + 38)
    tgt = {1: (4, -16, 23), 2: (26, -65.5, 25), 4: (35, -56, 25), 5: (36, -32, 19), 6: (36, 0, sz + tip),
           7: (mx, 0, sz + tip), 8: (90, q + 6, 11), 9: (36, q + 5, 22), 10: (100, q + 1, 10), 11: (20, 6, 24.5),
           12: (48, -63, 4.5), 13: (51, q + 40, 10), 14: (mx, 30, sz + 8)}
    pts = sorted(((vA.p(t), it) for it, t in tgt.items()), key=lambda t: t[0][0])
    upper = [t for t in pts if t[0][1] >= vA.o[1]]
    lower = [t for t in pts if t[0][1] < vA.o[1]]
    for row, by in ((upper, vA.o[1] + size[0] / 2 + 22), (lower, vA.o[1] - size[0] / 2 - 22)):
        xs = np.linspace(vA.o[0] - 75, vA.o[0] + 75, len(row)) if len(row) > 1 else [row[0][0][0]]
        for (p, it), bx in zip(row, xs):
            ey = by - 4 if by > vA.o[1] else by + 4
            s.ax.plot([p[0], bx], [p[1], ey], color="k", lw=LW_THIN)
            s.ax.plot(*p, "k.", ms=2)
            s.ax.add_patch(Circle((bx, by), 4, facecolor="white", edgecolor="k", lw=LW_THIN * 2, zorder=3))
            s.text(bx, by, str(it), ha="center", va="center", size=FS, zorder=4)
    pc = vB.p((26, -67, 26.5)); bc = (pc[0] + 30, pc[1] + 25)
    s.ax.plot([pc[0], bc[0]], [pc[1], bc[1] - 4], color="k", lw=LW_THIN); s.ax.plot(*pc, "k.", ms=2)
    s.ax.add_patch(Circle(bc, 4, facecolor="white", edgecolor="k", lw=LW_THIN * 2, zorder=3))
    s.text(*bc, "3", ha="center", va="center", size=FS, zorder=4)
    x0c, x1c, y0c, y1c, z0c, z1c = P.wrist_cam_box_mm()
    for it, pt, off in ((26, (x0c - 1.5, y0c, z1c - 12), (28, 22)), (27, ((x0c + x1c) / 2, y0c, z1c - 8), (30, -6))):
        pc = vB.p(pt); bc = (pc[0] + off[0], pc[1] + off[1])
        s.ax.plot([pc[0], bc[0] - 4], [pc[1], bc[1]], color="k", lw=LW_THIN); s.ax.plot(*pc, "k.", ms=2)
        s.ax.add_patch(Circle(bc, 4, facecolor="white", edgecolor="k", lw=LW_THIN * 2, zorder=3))
        s.text(*bc, str(it), ha="center", va="center", size=FS, zorder=4)
    s.dim("h", vA, (lo[0], lo[1], hi[2]), (lo[0], hi[1], hi[2]), 8)
    s.dim("v", vA, (lo[0], hi[1], hi[2]), (hi[0], hi[1], hi[2]), 12)
    tcp = P.tcp_offset_m() * 1000
    s.dim("v", vA, (0, lo[1], 0), (tcp, lo[1], 0), -10, f"TCP {tcp:.0f}")
    s.dim("h", vB, (0, 0, lo[2]), (0, 0, hi[2]), 8)
    s.notes(28, 70, ["Item numbers refer to the bill of materials (sheet 2, docs/bom.md); fasteners are listed there "
                     "and not drawn. Gears shown simplified.",
                     "Assembly: gear (6) pressed on the screw (5); nut sliders (9) screwed on from the ends, RH on +y; "
                     "bearings (15) and blocks (4);",
                     "jaws (8) to carriages (13) and nut sliders. Run the jaws once over the full stroke before "
                     "tightening the jaw-to-nut-slider screws (21).",
                     "Stroke 6 to 60 mm opening; clamp force 40 N per jaw, set by the motor current limit; "
                     "self-locking drive (Calc).",
                     "Wrist camera (27, D405) on its bracket (26): front glass flush with the jaw face, looking "
                     "along the gripper axis; USB-C cable along the arm (not drawn).",
                     f"Total mass {bom_total():.0f} g including fasteners (CAD + catalogue values)."])
    s.title_block("Parallel gripper, assembly", "HIQ-G-000", "-", bom_total(), "1:1", sheet="1/2")
    s.save(pdf, "HIQ-G-000_assembly")
    # sheet 2: bill of materials
    s = Sheet("A3")
    rows = [[r[0], r[1], r[2], r[3], r[4], r[5], f"{r[6]:.1f}"] for r in bom.items()]
    s.text(28, 278, "Bill of materials, parallel gripper HIQ-G-000", size=11, weight="bold")
    s.table(28, 272, ["item", "part no.", "description", "qty", "make/buy", "material / standard", "mass g"], rows,
            [11, 24, 112, 10, 18, 46, 16], size=6.5, row_h=8.0)
    s.title_block("Parallel gripper, bill of materials", "HIQ-G-000", "-", bom_total(), "-", sheet="2/2")
    s.save(pdf, "HIQ-G-000_bom")


def bom_total():
    return sum(r[3] * r[6] for r in bom.items())


def main():
    os.makedirs(OUT, exist_ok=True)
    with PdfPages(os.path.join(OUT, "gripper_drawings.pdf")) as pdf:
        for fn in (assembly, flange, housing, cover, bearing_block, lead_screw, gear, jaw, nut_slider, motor_plate,
                   camera_bracket):
            fn(pdf)
            print("drew", fn.__name__)


if __name__ == "__main__":
    main()
