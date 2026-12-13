"""Measured pick-and-place success rates (Sim): N seeded episodes, each with every component once in random order,
random belt position (+-35 mm across the belt, 0.22-0.40 m along it) and random yaw.

    uv run python tools/run_trials.py                      # 100 episodes, ground-truth part poses
    uv run python tools/run_trials.py --noise 2,2          # with a perception-like pose error: 2 mm, 2 deg (1 sigma)
    uv run python tools/run_trials.py --perception net     # poses from the head camera: PartNet (or: classical)
    uv run python tools/run_trials.py --perception net --defects 0.2   # 20 % defective parts, wrist-camera inspection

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
    seed, noise, perception, wrist, defects, faults, retries, grasp = args
    global _cell, _est
    from sim.cell import Cell
    from sim.pick_place import run_episode
    if _cell is None:
        _cell = Cell(); _cell.grasp_policy = None
    rng = np.random.default_rng(seed)
    pose_noise = None if noise is None else (noise[0] / 1000.0, np.radians(noise[1]))
    est = None
    if perception != "truth":
        from perception.estimator import ESTIMATORS
        if _est is None:
            _est = ESTIMATORS[perception](_cell, np.random.default_rng(0), wrist=wrist)
        _est.rng = np.random.default_rng(seed + 1_000_000)                 # sensor noise, separate from the task
        _est.new_robot(_est.rng)                                           # each episode: new calibration errors
        if defects and getattr(_est, "inspector", None) is None:
            from perception.inspect import Inspector
            _est.inspector = Inspector()
        est = _est
    d_rng = np.random.default_rng(seed + 2_000_000) if defects else None      # which parts are defective
    from sim.faults import Faults
    _cell.faults = Faults(_cell, np.random.default_rng(seed + 3_000_000)) if faults else None
    _cell.retries = retries
    if grasp == "sac" and getattr(_cell, "grasp_policy", None) is None:
        from rl.policy import GraspPolicy
        _cell.grasp_policy = GraspPolicy(_cell, np.random.default_rng(seed + 4_000_000))
    if _cell.grasp_policy is not None:
        _cell.grasp_policy.rng = np.random.default_rng(seed + 4_000_000)
    rows = run_episode(_cell, rng, pose_noise, estimator=est, defect_rng=d_rng, defect_rate=defects)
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
    ap.add_argument("--defects", type=float, default=0.0,
                    help="fraction of defective parts; > 0 turns on the wrist-camera inspection (needs a camera estimator)")
    ap.add_argument("--faults", action="store_true", help="inject nudges, grip slips and knocks (sim/faults.py)")
    ap.add_argument("--retries", type=int, default=0,
                    help="recovery: grasp retries after a miss or a drop, and a wrist-camera check of each placement")
    ap.add_argument("--grasp", choices=["scripted", "sac"], default="scripted",
                    help="sac: the learned closed-loop grasp policy (models/grasp_sac.zip) instead of the scripted "
                         "descent; use with --head-only (the policy does its own wrist-camera search)")
    a = ap.parse_args()
    if a.grasp == "sac" and (a.perception == "truth" or not a.head_only):
        ap.error("--grasp sac needs --perception net or classical with --head-only")
    if a.retries and (a.perception == "truth" or a.head_only):
        ap.error("--retries needs --perception net or classical with the wrist camera")
    if a.defects and (a.perception == "truth" or a.head_only):
        ap.error("--defects needs --perception net or classical with the wrist camera")
    noise = None if a.noise is None else tuple(float(v) for v in a.noise.split(","))
    if a.perception != "truth":
        tag = f"camera_{a.perception}" + ("_head_only" if a.head_only else "")
        source = {"net": "head camera, PartNet (learned)", "classical": "head camera, classical depth baseline"}[a.perception]
        source += ", head camera only" if a.head_only else ", then a second look with the wrist camera"
        if a.defects:
            tag += f"_defects{round(a.defects * 100)}"
            source += f"; {a.defects:.0%} of the parts defective, inspected by InspectNet on the wrist camera"
        if a.grasp == "sac":
            tag += "_sac"; source += "; grasp by the learned SAC policy (wrist camera, closed loop)"
        if a.faults:
            tag += "_faults"; source += "; injected faults (nudge 15 %, slip 10 %, knock 10 % per attempt)"
        if a.retries:
            tag += f"_recovery{a.retries}"; source += f"; recovery on (up to {a.retries} retries, placement check)"
    else:
        tag = "ground_truth" if noise is None else f"noise_{noise[0]:g}mm_{noise[1]:g}deg"
        source = ("simulator ground truth" if noise is None
                  else f"ground truth + Gaussian error {noise[0]:g} mm / {noise[1]:g} deg (1 sigma)")
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [r for ep in pool.map(_episode, [(s, noise, a.perception, not a.head_only, a.defects, a.faults, a.retries, a.grasp) for s in range(a.episodes)]) for r in ep]
    wall = time.time() - t0

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    fields = ["seed", "part", "result", "place_err_mm", "grip_width_mm", "cycle_s", "t_start", "seen_as", "head_err_mm", "est_err_mm",
              "defect", "inspect", "p_defect", "attempts", "recovered_from", "slot_check",
              "policy_steps"]
    with open(os.path.join(ROOT, "results", f"pick_place_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    by_part = defaultdict(list)
    for r in rows:
        by_part[r["part"]].append(r)
    ok = [r for r in rows if r["result"] == "placed"]

    def good(r):                    # the right outcome: a good part in its compartment, a defective one in the bin
        return r["result"] == ("placed" if r.get("defect", "ok") == "ok" else "rejected")

    def outcome(r):
        if good(r):
            return "correct"
        if r["result"] == "rejected":
            return "false_reject"
        if r["result"] == "placed":
            return "defect_escaped"
        return r["result"]
    crit = ("success = a good part rests inside its own compartment, a defective part lands in the reject bin"
            if a.defects else "success = the part rests inside its own compartment")
    lines = [f"HumanoidIQ pick-and-place, conveyor -> rack (Sim)",
             f"{a.episodes} episodes x 5 parts = {len(rows)} attempts; part poses: {source}",
             f"{crit}; 95 % intervals are Wilson score intervals",
             "", f"{'part':10s} {'success':>8s} {'95 % CI':>16s}  failures"]
    for p in sorted(by_part):
        rs = by_part[p]; k = sum(good(r) for r in rs); lo, hi = wilson(k, len(rs))
        fails = Counter(outcome(r) for r in rs if not good(r))
        lines.append(f"{p:10s} {k:3d}/{len(rs):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  {dict(fails) or '-'}")
    k = sum(good(r) for r in rows); lo, hi = wilson(k, len(rows))
    lines.append(f"{'all':10s} {k:3d}/{len(rows):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  "
                 f"{dict(Counter(outcome(r) for r in rows if not good(r))) or '-'}")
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
    if a.defects:
        insp = [r for r in rows if r.get("inspect")]
        bad = [r for r in insp if r["defect"] != "ok"]; gd = [r for r in insp if r["defect"] == "ok"]
        caught = sum(r["inspect"] != "ok" for r in bad); fr = sum(r["inspect"] != "ok" for r in gd)
        lo1, hi1 = wilson(caught, len(bad)); lo2, hi2 = wilson(fr, len(gd))
        lines += ["", f"inspection (wrist camera, InspectNet), {len(insp)} parts inspected: "
                      f"{len(bad)} defective, {len(gd)} good",
                  f"  defective parts flagged  {caught}/{len(bad)} = {100 * caught / max(len(bad), 1):.1f} % "
                  f"({100 * lo1:.1f}-{100 * hi1:.1f})",
                  f"  good parts flagged       {fr}/{len(gd)} = {100 * fr / max(len(gd), 1):.1f} % "
                  f"({100 * lo2:.1f}-{100 * hi2:.1f})"]
        for dname in sorted({r["defect"] for r in bad}):
            rs = [r for r in bad if r["defect"] == dname]
            lines.append(f"  {dname:14s} flagged {sum(r['inspect'] != 'ok' for r in rs)}/{len(rs)}, named right "
                         f"{sum(r['inspect'] == dname for r in rs)}/{len(rs)}")
        rej = [r for r in rows if r["result"] == "rejected"]
        if rej:
            c = np.array([r["cycle_s"] for r in rej])
            lines.append(f"  cycle time of a rejected part (belt stopped -> back at ready): median {np.median(c):.2f} s")
    if a.retries:
        rec = [r for r in rows if r.get("recovered_from")]
        rec_ok = [r for r in rec if good(r)]
        lines += ["", f"recovery: {len(rec)} parts needed a retry, {len(rec_ok)} of them ended right "
                      f"({dict(Counter(f for r in rec for f in r['recovered_from']))} recovered from)"]
        chk = [r for r in rows if r.get("slot_check")]
        if chk:
            fl = [r for r in chk if r["slot_check"] == "flagged"]
            lines.append(f"placement check: {len(fl)} flagged of {len(chk)}; of the flagged, {sum(not good(r) for r in fl)}"
                         f" were really misplaced; misplaced but not flagged: "
                         f"{sum((not good(r)) and r['slot_check'] == 'ok' for r in chk)}")
        bad_rows = [r for r in rows if not good(r)]
        silent = [r for r in bad_rows if r["result"] in ("wrong_slot", "placed", "rejected", "not_settled")
                  and r.get("slot_check") != "flagged"]
        lines.append(f"failures the robot did not notice (silent): {len(silent)} of {len(bad_rows)}")
    lines.append(f"\nsimulated in {wall:.0f} s wall time on {a.workers} processes")
    txt = "\n".join(lines)
    with open(os.path.join(ROOT, "results", f"pick_place_{tag}.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
