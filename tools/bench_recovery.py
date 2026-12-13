"""Recovery test bench (phase 7, Sim): how often does the robot get a part back after it slipped out of the hand?

One part per episode, PartNet + wrist camera, a slip forced on the first lift and no other faults, up to 2 retries.
The full trial (tools/run_trials.py --faults --retries 2) has only ~10 % slips, so it sees few of the hard cases
(a gear on its edge, a shaft at a side guide); this bench sees one in every episode.

    uv run python tools/bench_recovery.py --episodes 100              # all five parts
    uv run python tools/bench_recovery.py --episodes 100 --part gear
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
    seed, part = args
    global _cell, _est
    from perception.estimator import ESTIMATORS
    from sim.cell import Cell
    from sim.faults import Faults
    from sim.pick_place import run_episode
    if _cell is None:
        _cell = Cell(); _cell.grasp_policy = None
        _est = ESTIMATORS["net"](_cell, np.random.default_rng(0), wrist=True)
    _est.rng = np.random.default_rng(seed + 1_000_000); _est.new_robot(_est.rng)

    class FirstLiftSlips(Faults):
        lifts = 0

        def draw(self, kind):
            if kind != "slip":
                return False
            self.lifts += 1
            return self.lifts == 1

    _cell.faults = FirstLiftSlips(_cell, np.random.default_rng(seed + 3_000_000))
    _cell.retries = 2
    r = run_episode(_cell, np.random.default_rng(seed), None, order=[part], estimator=_est)[0]
    return dict(seed=seed, part=part, result=r["result"], recovered_from=r["recovered_from"], cycle_s=r.get("cycle_s"),
                tipped=r.get("tipped", 0), rolled=r.get("rolled", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--part", choices=P.COMPONENTS, default=None)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    parts = [a.part] if a.part else list(P.COMPONENTS)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(_episode, [(s, p) for p in parts for s in range(a.episodes)], chunksize=1)
    lines = ["HumanoidIQ recovery bench (Sim): one part per episode, slip forced on the first lift, no other faults,",
             "up to 2 retries; PartNet + wrist camera. 95 % intervals are Wilson score intervals.", "",
             "part        recovered        95 % CI  pushed over / rolled  failures"]
    for p in parts:
        rs = [r for r in rows if r["part"] == p]
        k = sum(r["result"] == "placed" for r in rs); lo, hi = wilson(k, len(rs))
        fails = dict(collections.Counter(r["result"] for r in rs if r["result"] != "placed"))
        lines.append(f"{p:9s} {k:4d}/{len(rs):<4d} {100 * lo:6.1f}-{100 * hi:5.1f} %  "
                     f"{sum(r['tipped'] > 0 for r in rs):5d} / {sum(r['rolled'] > 0 for r in rs):<5d}         {fails or '-'}")
    cs = [r["cycle_s"] for r in rows if r["result"] == "placed" and r["cycle_s"]]
    lines += ["", f"robot cycle time of a recovered part: median {np.median(cs):.1f} s, max {np.max(cs):.1f} s",
              f"simulated in {time.time() - t0:.0f} s wall time on {a.workers} processes"]
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(ROOT, "results", "recovery_bench" + (f"_{a.part}" if a.part else ""))
    with open(out + ".txt", "w") as f:
        f.write(txt + "\n")
    with open(out + ".json", "w") as f:
        json.dump(rows, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


if __name__ == "__main__":
    main()
