"""Synthetic training data for the part detector (Sim): head-camera images of one part resting in the conveyor's stop
zone, labelled from the simulator.

Each sample places a random part at a random position and heading in (and a little beyond) the zone where parts come
to rest at the light barrier, lets it settle, and renders the head camera. Domain randomization: light intensity and
direction, part and belt colour, waist posture (moves the head), a fresh camera calibration error, depth noise.

Stored per sample (network crop, 128 x 128, from a 256 x 256 region of interest around the stop zone):
  rgb      uint8  colour
  height   uint8  height above the belt plane in 0.25 mm steps (0-63.75 mm), from depth and the nominal camera pose
  label    part class, pixel of the part centre in the crop, heading modulo pi, part centre in the world
  cam      nominal camera pose and the ROI origin, to turn a predicted pixel back into a world point

    uv run python tools/make_vision_data.py [--n 12000] [--workers 8]     -> data/vision/parts.npz
"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from perception.estimator import height_map, to_net  # noqa: E402

CLASSES = list(P.COMPONENTS)
_W = {}


def _init():
    from sim.cell import Cell
    from sim.camera import HeadCamera
    from sim import pick_place as pp
    cell = Cell(); pp.start_episode(cell)
    m = cell.m
    part_geoms = {n: [g for g in cell.part_geoms[n] if m.geom_group[g] != 3] for n in CLASSES}
    belt_vis = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("conveyor").id and m.geom_group[g] != 3]
    _W.update(cell=cell, cam=HeadCamera(m), pp=pp, base_rgba=m.geom_rgba.copy(), base_light=m.light_diffuse.copy(),
              base_dir=m.light_dir.copy(), part_geoms=part_geoms, belt_vis=belt_vis,
              waist=[m.jnt_qposadr[m.joint(j).id] for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")])


def randomize(rng):
    W = _W; m = W["cell"].m
    m.geom_rgba[:] = W["base_rgba"]
    for n, gs in W["part_geoms"].items():
        k = rng.uniform(0.8, 1.15)
        for g in gs:
            m.geom_rgba[g, :3] = np.clip(W["base_rgba"][g, :3] * k + rng.normal(0, 0.03, 3), 0, 1)
    for g in W["belt_vis"]:
        m.geom_rgba[g, :3] = np.clip(W["base_rgba"][g, :3] * rng.uniform(0.85, 1.15) + rng.normal(0, 0.03, 3), 0, 1)
    m.light_diffuse[:] = W["base_light"] * rng.uniform(0.6, 1.4, (m.nlight, 1))
    dirs = W["base_dir"] + rng.normal(0, 0.15, W["base_dir"].shape)
    m.light_dir[:] = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def sample(seed, name=None):
    """One labelled sample. Returns a dict, or None if the part ended outside the crop."""
    from sim.camera import ROI
    W = _W; cell, cam, pp = W["cell"], W["cam"], W["pp"]
    rng = np.random.default_rng(seed)
    name = name or CLASSES[rng.integers(len(CLASSES))]
    randomize(rng)
    cam.calib_error(rng)
    from sim.scene import PARK
    for n in CLASSES:                                                         # everything else parked
        cell.place_part(n, list(PARK[n]), 0.0)
    x = P.CONV["centre_x"] + rng.uniform(-0.05, 0.05)
    y = cell.barrier_y + rng.uniform(-0.03, 0.09)
    cell.place_part(name, [x, y, P.SURFACE_Z + pp.GEOM[name]["half_h"] + 0.002], rng.uniform(-np.pi, np.pi))
    cell.wait(0.2)
    q0 = cell.d.qpos[W["waist"]].copy()
    cell.d.qpos[W["waist"]] = q0 + rng.normal(0, np.radians(1.5), 3)          # head pose varies with the waist
    mujoco.mj_forward(cell.m, cell.d)
    rgb, depth = cam.capture(cell.d, rng)
    pos, rot = cell.part_pose(name)
    u0, v0 = cam.roi(cell.d, cell)
    # label: where the part centre appears in the rendered image (the true, mis-calibrated camera)
    p_true = cam.nominal_pose(cell.d)[0] + cam.err_pos
    R_true = cam.err_rot.as_matrix() @ cam.nominal_pose(cell.d)[1]
    pc = R_true.T @ (pos - p_true)
    uv = np.array([cam.cx + cam.fx * pc[0] / -pc[2], cam.cy - cam.fy * pc[1] / -pc[2]])
    p_nom, R_nom = cam.nominal_pose(cell.d)
    h = height_map(cam, cell.d, depth, u0, v0, ROI)
    rgb_n, h_n = to_net(rgb[v0:v0 + ROI, u0:u0 + ROI], h)
    cell.d.qpos[W["waist"]] = q0
    mujoco.mj_forward(cell.m, cell.d)
    uv_net = (uv - [u0, v0]) / 2
    if not (8 <= uv_net[0] <= 120 and 8 <= uv_net[1] <= 120) or pos[2] < P.SURFACE_Z:
        return None
    yaw = rot.as_euler("ZYX")[0]
    return dict(rgb=rgb_n, height=h_n, cls=CLASSES.index(name), uv=uv_net.astype(np.float32),
                yaw=np.float32(pp.wrap_half_pi(yaw)), pos=pos.astype(np.float32),
                cam_p=p_nom.astype(np.float32), cam_R=R_nom.astype(np.float32), roi=np.array([u0, v0], np.int32))


def _work(seeds):
    out = []
    for s in seeds:
        r = sample(int(s))
        if r is not None:
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed0", type=int, default=1_000_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "vision", "parts.npz"))
    a = ap.parse_args()
    t0 = time.time()
    seeds = np.arange(a.seed0, a.seed0 + int(a.n * 1.05))                    # a few land outside the crop
    chunks = np.array_split(seeds, a.workers * 8)
    with Pool(a.workers, initializer=_init) as pool:
        rows = [r for part in pool.map(_work, chunks) for r in part][:a.n]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}, classes=np.array(CLASSES))
    counts = np.bincount([r["cls"] for r in rows], minlength=len(CLASSES))
    print(f"{len(rows)} samples ({dict(zip(CLASSES, counts.tolist()))}) in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
