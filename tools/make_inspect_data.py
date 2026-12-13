"""Synthetic training data for defect inspection (Sim): wrist-camera crops of one part, good or defective, seen from
the look pose the robot uses before the grasp (sim/pick_place.py look_pose).

Per sample: a random part type; half the samples good, the other half one of that part's defects (sim/defects.py),
equally likely. The part rests at a random spot of the stop zone with a random heading. The look pose is planned from
a head-camera-like estimate (true centre + 4 mm, 1 sigma), as in the closed loop; the crop is centred on a refined
estimate (true centre + 1 mm). Domain randomization as for PartNet (lights, colours) plus a fresh wrist-camera
calibration error and depth noise per sample. The arm is set to the look pose kinematically (no motion is simulated).

    uv run python tools/make_inspect_data.py [--n 16000] [--workers 8]     -> data/inspect/inspect.npz
"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
from cad import params as P  # noqa: E402

CLASSES = list(P.COMPONENTS)
_W = {}


def _init():
    import make_vision_data as mv
    from sim.camera import WristCamera
    mv._init()
    _W.update(mv=mv, cell=mv._W["cell"], cam=WristCamera(mv._W["cell"].m), pp=mv._W["pp"])


def sample(seed):
    from sim.defects import LABELS
    from sim.ik import down_pose_matrix
    from sim.scene import PARK
    from perception.inspect import wrist_crop
    W = _W; cell, cam, pp, mv = W["cell"], W["cam"], W["pp"], W["mv"]
    rng = np.random.default_rng(seed)
    name = CLASSES[rng.integers(len(CLASSES))]
    defect = "ok" if rng.random() < 0.5 else str(rng.choice(P.DEFECTS["types"][name]))
    mv.randomize(rng)
    cell.defects.clear(); cell.defects.apply(name, defect, rng)
    cam.calib_error(rng)
    for n in CLASSES:
        cell.place_part(n, list(PARK[n]), 0.0)
    x = P.CONV["centre_x"] + rng.uniform(-0.035, 0.035)
    y = cell.barrier_y + rng.uniform(-0.02, 0.06)
    cell.place_part(name, [x, y, P.SURFACE_Z + pp.GEOM[name]["half_h"] + 0.002], rng.uniform(-np.pi, np.pi))
    cell.wait(0.2)
    pos, rot = cell.part_pose(name)
    if pos[2] < P.SURFACE_Z:
        return None
    head_xy = pos[:2] + np.clip(rng.normal(0, 0.004, 2), -0.012, 0.012)        # first estimate, head camera
    yaw = rot.as_euler("ZYX")[0] + rng.normal(0, np.radians(1.0))
    if pp.GEOM[name]["axis"] == "any":
        cands = list(rng.permutation(np.radians(np.arange(-90, 90, 30))))
    else:
        a = pp.wrap_half_pi(yaw + np.pi / 2); cands = [a, a + np.pi]
    q_look = None
    for ang in cands:
        q_look = pp.look_pose(cell, head_xy, down_pose_matrix(ang), cell.q_ready)
        if q_look is not None:
            break
    if q_look is None:
        return None
    d = cell.d
    q_keep = d.qpos[cell.chain_qadr].copy(); f_keep = [d.qpos[a] for a in cell.finger_qadr]
    d.qpos[cell.chain_qadr] = q_look
    for a in cell.finger_qadr:
        d.qpos[a] = min(pp.GEOM[name]["width"] + 0.03, pp.MAX_OPEN) / 2
    mujoco.mj_forward(cell.m, d)
    rgb, depth = cam.capture(d, rng)
    pts = cam.points(d, depth)
    centre = np.r_[pos[:2] + rng.normal(0, 0.001, 2), pos[2]]                  # refined estimate
    rgb_n, h_n = wrist_crop(cam, d, rgb, pts, centre)
    d.qpos[cell.chain_qadr] = q_keep
    for a, v in zip(cell.finger_qadr, f_keep):
        d.qpos[a] = v
    mujoco.mj_forward(cell.m, d)
    return dict(rgb=rgb_n, height=h_n, label=LABELS.index(defect), part=CLASSES.index(name))


def _work(seeds):
    return [r for r in (sample(int(s)) for s in seeds) if r is not None]


def main():
    from sim.defects import LABELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed0", type=int, default=3_000_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "inspect", "inspect.npz"))
    a = ap.parse_args()
    t0 = time.time()
    seeds = np.arange(a.seed0, a.seed0 + int(a.n * 1.03))
    with Pool(a.workers, initializer=_init) as pool:
        rows = [r for part in pool.map(_work, np.array_split(seeds, a.workers * 8)) for r in part][:a.n]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
                        labels=np.array(LABELS), classes=np.array(CLASSES))
    counts = np.bincount([r["label"] for r in rows], minlength=len(LABELS))
    print(f"{len(rows)} samples ({dict(zip(LABELS, counts.tolist()))}) in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
