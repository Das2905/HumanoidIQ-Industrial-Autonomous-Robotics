"""Finite-element check of the jaw (finger) under the full clamp force, against beam theory in tools/calc.py.

Geometry: the jaw STEP exported by cad/build.py (one piece: base plate, ear and finger beam, EN AW-7075 T6).
Mesh: gmsh, quadratic tetrahedra (scikit-fem ElementTetP2), linear elasticity.
Boundary conditions: the base-plate face that sits on the MGN9C carriage (x = 55 mm, |z| <= 10 mm) is fixed (the
four M3 screws and the preload are idealised as a rigid clamp); the clamp force (40 N) is a uniform traction on the
finger face under the pad (30 mm x 22 mm), pointing away from the workpiece.
Results: von Mises stress, displacement, and two comparisons with beam theory: the pad-centre deflection and the
bending stress at a section between the root and the pad (away from the root corner, where beam theory does not
hold).

    uv run python tools/fea_finger.py [--size 1.2]   -> results/fea_finger.png, results/fea_finger.json
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402

E, NU, RP = 71.7e3, 0.33, 430.0                      # EN AW-7075 T6: MPa
G = P.GRIPPER


def mesh_jaw(size):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(os.path.join(ROOT, "cad", "step", "gripper", "jaw_l.step"))
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 3)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    p = xyz.reshape(-1, 3)
    idx = {t: i for i, t in enumerate(tags)}
    etypes, _, enodes = gmsh.model.mesh.getElements(3)
    tets = np.array([idx[t] for t in enodes[list(etypes).index(4)]]).reshape(-1, 4)
    gmsh.finalize()
    used = np.unique(tets)                           # drop nodes only on curves/surfaces of other entities
    remap = -np.ones(len(p), int); remap[used] = np.arange(len(used))
    return p[used], remap[tets]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--size", type=float, default=1.2)
    a = ap.parse_args()
    import skfem as fem
    from skfem.models.elasticity import linear_elasticity, lame_parameters
    from skfem.helpers import dot

    p, t = mesh_jaw(a.size)
    y0 = p[:, 1].min()                               # jaw drawn fully open: pad face at y0, finger face at y0 + pad_t
    yf = y0 + G["pad_t"]
    x_face, x_tip = P.jaw_face_x(), P.jaw_face_x() + G["finger_len"]
    x_pad0 = x_tip - G["pad_len"]
    m = fem.MeshTet(p.T, t.T)
    e = fem.ElementVector(fem.ElementTetP2())
    ib = fem.Basis(m, e, intorder=4)
    lam, mu = lame_parameters(E, NU)
    K = fem.asm(linear_elasticity(lam, mu), ib)

    tol = 1e-3
    fixed_f = m.facets_satisfying(lambda x: (np.abs(x[0] - x_face) < tol) & (np.abs(x[2]) <= 10.0 + tol))
    load_f = m.facets_satisfying(lambda x: (np.abs(x[1] - yf) < tol) & (x[0] >= x_pad0 - tol))
    fb = fem.FacetBasis(m, e, facets=load_f)
    area = fem.asm(fem.Functional(lambda w: 1.0 + 0 * w.x[0]), fem.FacetBasis(m, fem.ElementTetP1(), facets=load_f))
    traction = np.array([0.0, G["max_force_n"] / area, 0.0])            # +y: away from the part (left jaw)

    @fem.LinearForm
    def load(v, w):
        return dot(np.stack([traction[i] + 0 * w.x[0] for i in range(3)]), v)

    f = fem.asm(load, fb)
    D = ib.get_dofs(fixed_f).all()
    u = fem.solve(*fem.condense(K, f, D=D))
    print(f"mesh: {m.nelements} tets, {ib.N} dofs; load area {area:.1f} mm^2; total load {f.sum():.2f} N")

    # stresses at quadrature points
    uq = ib.interpolate(u)
    Gd = uq.grad                                                        # (3, 3, nel, nqp)
    eps = 0.5 * (Gd + Gd.transpose(1, 0, 2, 3))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = 2 * mu * eps
    for i in range(3):
        sig[i, i] += lam * tr
    s = sig
    vm = np.sqrt(0.5 * ((s[0, 0] - s[1, 1]) ** 2 + (s[1, 1] - s[2, 2]) ** 2 + (s[2, 2] - s[0, 0]) ** 2)
                 + 3 * (s[0, 1] ** 2 + s[1, 2] ** 2 + s[2, 0] ** 2))
    X = ib.global_coordinates().value                                   # (3, nel, nqp)

    # displacement at the pad centre (nearest node on the finger face)
    uy = u[ib.nodal_dofs[1]]
    nodes = m.p.T
    c = np.array([x_tip - G["pad_len"] / 2, yf, 0.0])
    k = np.argmin(np.linalg.norm(nodes - c, axis=1))
    d_pad = float(uy[k])
    d_max = float(np.max(np.linalg.norm(np.stack([u[ib.nodal_dofs[i]] for i in range(3)]), axis=0)))

    # beam theory, as in tools/calc.py: cantilever from the end of the 6 mm base plate to the pad centre
    F = G["max_force_n"]; b, h = G["finger_w"], G["finger_t"]
    Ib, W = b * h ** 3 / 12, b * h ** 2 / 6
    L = c[0] - (x_face + 6.0)
    d_beam = F * L ** 3 / (3 * E * Ib)
    x_sec = x_face + 6.0 + 10.0                                         # section 10 mm out from the root
    sig_beam = F * (c[0] - x_sec) / W
    sel = (np.abs(X[0] - x_sec) < 1.0)
    sig_fea = float(np.max(np.abs(s[0, 0][sel]))) if sel.any() else float("nan")   # bending stress sigma_xx
    vm_max = float(vm.max())
    imax = np.unravel_index(np.argmax(vm), vm.shape)
    loc = X[:, imax[0], imax[1]]
    out = dict(
        label="Sim (FEA)", elements=int(m.nelements), dofs=int(ib.N), mesh_size_mm=a.size,
        load_n=float(f.sum()), vm_max_mpa=vm_max, vm_max_at_mm=[float(v) for v in loc],
        margin_to_yield=RP / vm_max,
        pad_deflection_um=d_pad * 1000, max_displacement_um=d_max * 1000,
        beam_pad_deflection_um=d_beam * 1000,
        section_x_mm=x_sec, sigma_xx_section_fea_mpa=sig_fea, sigma_section_beam_mpa=sig_beam,
        note=("beam theory clamps the finger at the end of the base plate; the FEA also lets the 6 mm base plate and "
              "the root bend, so its deflection is larger. The peak von Mises stress sits in the R1 root fillet, where "
              "beam theory does not apply (stress concentration)."))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "fea_finger.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    plot(m, u, ib, vm, out)


def plot(m, u, ib, vm, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    bf = m.boundary_facets()
    tri = m.facets[:, bf].T
    el = m.f2t[0, bf]
    vm_el = vm.mean(axis=1)[el]
    disp = np.stack([u[ib.nodal_dofs[i]] for i in range(3)]).T
    scale = 2.0 / max(1e-9, np.abs(disp).max())                         # exaggerate to ~2 mm
    fig = plt.figure(figsize=(11, 4.8))
    for k, (title, pts, col) in enumerate([
            ("von Mises stress, MPa", m.p.T, vm_el),
            (f"displacement x{scale:.0f} (|u| max {out['max_displacement_um']:.1f} um)", m.p.T + scale * disp,
             np.linalg.norm(disp, axis=1)[tri].mean(axis=1) * 1000)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        norm = plt.Normalize(col.min(), np.percentile(col, 99.5))
        cmap = plt.get_cmap("viridis")
        pc = Poly3DCollection(pts[tri], facecolors=cmap(norm(col)), edgecolor="none")
        ax.add_collection3d(pc)
        mn, mx = m.p.min(axis=1), m.p.max(axis=1)
        ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1] - 20, mx[1] + 20); ax.set_zlim(mn[2] - 25, mx[2] + 25)
        ax.set_box_aspect((mx[0] - mn[0], mx[1] - mn[1] + 40, mx[2] - mn[2] + 50))
        ax.view_init(elev=28, azim=-60)
        ax.set_xlabel("x mm"); ax.set_ylabel("y mm"); ax.set_zlabel("z mm")
        ax.set_title(title, fontsize=10)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, shrink=0.6, label="MPa" if k == 0 else "um")
    fig.suptitle(f"Jaw, EN AW-7075 T6, {out['load_n']:.0f} N on the pad: peak von Mises {out['vm_max_mpa']:.1f} MPa "
                 f"(R1 root fillet), pad deflection {out['pad_deflection_um']:.1f} um  [Sim, FEA]", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "fea_finger.png"), dpi=150)


if __name__ == "__main__":
    main()
