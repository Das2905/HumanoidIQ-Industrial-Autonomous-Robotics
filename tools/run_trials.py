"""Measured pick-and-place success rates (Sim): N seeded episodes, each with every component once in random order,
random belt position (+-35 mm across the belt, 0.22-0.40 m along it) and random yaw.

    uv run python tools/run_trials.py                      # 100 episodes, ground-truth part poses
    uv run python tools/run_trials.py --noise 2,2          # with a perception-like pose error: 2 mm, 2 deg (1 sigma)
    uv run python tools/run_trials.py --perception net     # poses from the head camera: PartNet (or: classical)

Writes results/pick_place_<tag>.csv (one row per attempt) and results/pick_place_<tag>.txt (summary).
"""
import argparse, csv, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_cell = None
_est = None


def _episode(args):
    seed, noise, perception, wrist = args
    global _cell, _est
    from sim.cell import Cell
    from sim.pick_place import run_episode
    if _cell is None:
        _cell = Cell()
    rng = np.random.default_rng(seed)
    pose_noise = None if noise is None else (noise[0] / 1000.0, np.radians(noise[1]))
    est = None
    if perception != "truth":
        from perception.estimator import ESTIMATORS
        if _est is None:
            _est = ESTIMATORS[perception](_cell, np.random.default_rng(0), wrist=wrist)
        _est.rng = np.random.default_rng(seed + 1_000_000)                 # sensor noise, separate from the task
        _est.new_robot(_est.rng)                                           # each episode: new calibration errors
        est = _est
    rows = run_episode(_cell, rng, pose_noise, estimator=est)
    for r in rows:
        r["seed"] = seed
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--noise", type=str, default=None, help="pose error sigma 'mm,deg'")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--perception", choices=["truth", "net", "classical"], default="truth",
                    help="where the part pose comes from: simulator, PartNet on the head camera, or the classical baseline")
    ap.add_argument("--head-only", action="store_true", help="no second look with the wrist camera")
    a = ap.parse_args()
    noise = None if a.noise is None else tuple(float(v) for v in a.noise.split(","))
    if a.perception != "truth":
        tag = f"camera_{a.perception}" + ("_head_only" if a.head_only else "")
        source = {"net": "head camera, PartNet (learned)", "classical": "head camera, classical depth baseline"}[a.perception]
        source += ", head camera only" if a.head_only else ", then a second look with the wrist camera"
    else:
        tag = "ground_truth" if noise is None else f"noise_{noise[0]:g}mm_{noise[1]:g}deg"
        source = ("simulator ground truth" if noise is None
                  else f"ground truth + Gaussian error {noise[0]:g} mm / {noise[1]:g} deg (1 sigma)")
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [r for ep in pool.map(_episode, [(s, noise, a.perception, not a.head_only) for s in range(a.episodes)]) for r in ep]
    wall = time.time() - t0

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    fields = ["seed", "part", "result", "place_err_mm", "grip_width_mm", "cycle_s", "t_start", "seen_as", "head_err_mm", "est_err_mm"]
    with open(os.path.join(ROOT, "results", f"pick_place_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    by_part = defaultdict(list)
    for r in rows:
        by_part[r["part"]].append(r)
    ok = [r for r in rows if r["result"] == "placed"]
    lines = [f"HumanoidIQ pick-and-place, conveyor -> rack (Sim)",
             f"{a.episodes} episodes x 5 parts = {len(rows)} attempts; part poses: {source}",
             f"success = the part rests inside its own compartment; 95 % intervals are Wilson score intervals",
             "", f"{'part':10s} {'success':>8s} {'95 % CI':>16s}  failures"]
    for p in sorted(by_part):
        rs = by_part[p]; k = sum(r["result"] == "placed" for r in rs); lo, hi = wilson(k, len(rs))
        fails = Counter(r["result"] for r in rs if r["result"] != "placed")
        lines.append(f"{p:10s} {k:3d}/{len(rs):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  {dict(fails) or '-'}")
    k = len(ok); lo, hi = wilson(k, len(rows))
    lines.append(f"{'all':10s} {k:3d}/{len(rows):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  "
                 f"{dict(Counter(r['result'] for r in rows if r['result'] != 'placed')) or '-'}")
    lines.append(f"overall success rate {100 * k / len(rows):.1f} %")
    if ok:
        e = np.array([r["place_err_mm"] for r in ok]); c = np.array([r["cycle_s"] for r in ok])
        lines += ["", f"placement error (part centre to compartment centre), placed parts: median {np.median(e):.1f} mm, "
                      f"95th percentile {np.percentile(e, 95):.1f} mm, max {e.max():.1f} mm",
                  f"robot cycle time (belt stopped -> back at ready), placed parts: median {np.median(c):.2f} s, "
                  f"max {c.max():.2f} s (excludes belt travel)"]
    seen = [r for r in rows if r.get("seen_as")]
    if seen:
        acc = sum(r["seen_as"] == r["part"] for r in seen) / len(seen)
        ee = np.array([r["est_err_mm"] for r in seen if r["seen_as"] == r["part"]])
        eh = np.array([r["head_err_mm"] for r in seen if r["seen_as"] == r["part"]])
        lines += ["", f"perception: class correct {100 * acc:.2f} % ({sum(r['seen_as'] != r['part'] for r in seen)} wrong of "
                      f"{len(seen)}); centre error (correct class, includes camera calibration error):",
                  f"  head camera:  median {np.median(eh):.1f} mm, 95th percentile {np.percentile(eh, 95):.1f} mm, max {eh.max():.1f} mm"]
        if not a.head_only:
            lines.append(f"  final (after the wrist camera): median {np.median(ee):.1f} mm, 95th percentile "
                         f"{np.percentile(ee, 95):.1f} mm, max {ee.max():.1f} mm")
    lines.append(f"\nsimulated in {wall:.0f} s wall time on {a.workers} processes")
    txt = "\n".join(lines)
    with open(os.path.join(ROOT, "results", f"pick_place_{tag}.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
