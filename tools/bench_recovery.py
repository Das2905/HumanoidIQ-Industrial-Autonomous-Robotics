"""Recovery test bench (phase 7, Sim): how often does the robot get a part back after a fault?

One part per episode, PartNet + wrist camera, one fault forced in every episode and no other faults, up to 2 retries.
The full trial (tools/run_trials.py --faults --retries 2) has only ~10 % faults, so it sees few of the hard cases
(a gear on its edge, a shaft at a side guide, a part in the wrong compartment); this bench sees one in every episode.

    --fault slip       the part slips out of the hand on the first lift (default)
    --fault misplace   after the release the part ends up in another, empty rack compartment: second look, re-pick
    --fault knock      the rack is knocked after the release (the part stays in its compartment: false alarms)
    --physics          every episode with its own physics: friction of pads, parts, belt and fixtures, part mass and
                       contact softness scaled by random factors (sim.cell.Cell.PHYSICS_RANGES). The pushes, rolls
                       and slides depend on contact physics; this shows how sensitive they are to it. It is not a
                       substitute for tests on hardware.

    uv run python tools/bench_recovery.py --episodes 100              # all five parts
    uv run python tools/bench_recovery.py --episodes 100 --part gear
    uv run python tools/bench_recovery.py --episodes 100 --fault misplace --physics
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P                                                  # noqa: E402
from tools.run_trials import wilson                                          # noqa: E402

_cell = _est = None


def _episode(args):
    seed, part, fault, physics = args
    global _cell, _est
    from perception.estimator import ESTIMATORS
    from sim.cell import Cell
    from sim.faults import Faults
    from sim.pick_place import run_episode
    if _cell is None:
        _cell = Cell(); _cell.grasp_policy = None
        _est = ESTIMATORS["net"](_cell, np.random.default_rng(0), wrist=True)
    _est.rng = np.random.default_rng(seed + 1_000_000); _est.new_robot(_est.rng)
    factors = _cell.randomize_physics(np.random.default_rng(seed + 5_000_000) if physics else None)

    class FirstLiftSlips(Faults):
        lifts = 0

        def draw(self, kind):
            if kind != "slip":
                return False
            self.lifts += 1
            return self.lifts == 1

    if fault == "slip":
        _cell.faults = FirstLiftSlips(_cell, np.random.default_rng(seed + 3_000_000))
    else:
        _cell.faults = Faults(_cell, np.random.default_rng(seed + 3_000_000), rates={fault: 1.0})
    _cell.retries = 2
    r = run_episode(_cell, np.random.default_rng(seed), None, order=[part], estimator=_est)[0]
    return dict(seed=seed, part=part, result=r["result"], recovered_from=r.get("recovered_from"),
                cycle_s=r.get("cycle_s"), tipped=r.get("tipped", 0), rolled=r.get("rolled", 0),
                slot_check=r.get("slot_check"), repicked=r.get("repicked", 0), slid=r.get("slid", 0),
                physics=factors)


def physics_table(rows):
    """Success in the lower and upper half of each factor's range."""
    from sim.cell import Cell
    out = ["", "success by physics factor (lower / upper half of its range):"]
    for k, (lo, hi) in Cell.PHYSICS_RANGES.items():
        mid = (lo + hi) / 2
        cells = []
        for sel in ((lambda x: x < mid), (lambda x: x >= mid)):
            rs = [r for r in rows if sel(r["physics"][k])]
            n = sum(r["result"] == "placed" for r in rs)
            cells.append(f"{n:4d}/{len(rs):<4d} {100 * n / max(len(rs), 1):5.1f} %")
        out.append(f"  {k:13s} x{lo:.2f}-{mid:.2f}: {cells[0]}   x{mid:.2f}-{hi:.2f}: {cells[1]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--part", choices=P.COMPONENTS, default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--fault", choices=["slip", "misplace", "knock"], default="slip")
    ap.add_argument("--physics", action="store_true", help="random friction, mass and contact softness per episode")
    a = ap.parse_args()
    parts = [a.part] if a.part else list(P.COMPONENTS)
    from multiprocessing import Pool
    from sim.cell import Cell
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(_episode, [(s, p, a.fault, a.physics) for p in parts for s in range(a.episodes)], chunksize=1)
    what = {"slip": "slip forced on the first lift", "misplace": "part moved into another, empty rack compartment "
            "after the release", "knock": "rack knocked after the release"}[a.fault]
    lines = [f"HumanoidIQ recovery bench (Sim): one part per episode, {what}, no other faults,",
             "up to 2 retries; PartNet + wrist camera. 95 % intervals are Wilson score intervals.",
             ("Physics randomized per episode: " + ", ".join(f"{k} x{lo}-{hi}" for k, (lo, hi) in
                                                             Cell.PHYSICS_RANGES.items()))
             if a.physics else "Nominal physics.", ""]
    if a.fault == "slip":
        lines.append("part        recovered        95 % CI  pushed over / rolled  failures")
    else:
        lines.append("part          placed         95 % CI  check: ok / second look / re-picked (slid) / flagged   silent")
    for p in parts:
        rs = [r for r in rows if r["part"] == p]
        k = sum(r["result"] == "placed" for r in rs); lo, hi = wilson(k, len(rs))
        fails = dict(collections.Counter(r["result"] for r in rs if r["result"] != "placed"))
        if a.fault == "slip":
            lines.append(f"{p:9s} {k:4d}/{len(rs):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  "
                         f"{sum(r['tipped'] > 0 for r in rs):5d} / {sum(r['rolled'] > 0 for r in rs):<5d}         "
                         f"{fails or '-'}")
        else:
            ck = collections.Counter(r["slot_check"] for r in rs)
            silent = sum(r["result"] != "placed" and str(r["slot_check"]).startswith("ok") for r in rs)
            lines.append(f"{p:9s} {k:4d}/{len(rs):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %         {ck['ok']:3d} / "
                         f"{ck['ok (second look)']:3d} / {ck['ok (re-picked)']:3d} ({sum(r['slid'] > 0 for r in rs):2d})"
                         f" / {ck['flagged']:3d}       {silent:3d}")
    k = sum(r["result"] == "placed" for r in rows); lo, hi = wilson(k, len(rows))
    lines.append(f"{'all':9s} {k:4d}/{len(rows):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %")
    if a.physics:
        lines += physics_table(rows)
    cs = [r["cycle_s"] for r in rows if r["result"] == "placed" and r["cycle_s"]]
    lines += ["", f"robot cycle time of a recovered part: median {np.median(cs):.1f} s, max {np.max(cs):.1f} s",
              f"simulated in {time.time() - t0:.0f} s wall time on {a.workers} processes"]
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(ROOT, "results", "recovery_bench" + ("" if a.fault == "slip" else f"_{a.fault}")
                       + ("_physics" if a.physics else "") + (f"_{a.part}" if a.part else ""))
    with open(out + ".txt", "w") as f:
        f.write(txt + "\n")
    with open(out + ".json", "w") as f:
        json.dump(rows, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
