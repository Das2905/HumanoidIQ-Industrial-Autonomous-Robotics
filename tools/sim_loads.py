"""Loads measured in the simulation (Sim), to cross-check the hand calculations in tools/calc.py.

During N pick-and-place episodes it records, while a part is held: the part's acceleration, the clamping force
between each pad and the part (MuJoCo contact forces), the gripper drive force, and the torques of the G1's right
wrist joints (whole episode).

    uv run python tools/sim_loads.py [--episodes 20]      -> results/sim_loads.json
"""
import argparse, json, os, sys
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sim.cell import Cell, CTRL_DT  # noqa: E402
from sim.pick_place import run_episode  # noqa: E402
from cad import params as P  # noqa: E402

WRIST = ["right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    cell = Cell(); m, d = cell.m, cell.d
    act = {n: next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == m.joint(n).id) for n in WRIST}
    pads = {m.geom("pad_left").id: "left", m.geom("pad_right").id: "right"}
    peak = {"part_acc_mps2": {}, "pad_force_n": {}, "wrist_torque_nm": {n: 0.0 for n in WRIST}, "gripper_drive_n": 0.0}
    prev_v = {}
    f6 = np.zeros(6)

    samples = {n: [] for n in WRIST}

    def cb(c):
        for n in WRIST:
            samples[n].append(abs(float(d.actuator_force[act[n]])))
            peak["wrist_torque_nm"][n] = max(peak["wrist_torque_nm"][n], abs(float(d.actuator_force[act[n]])))
        peak["gripper_drive_n"] = max(peak["gripper_drive_n"], abs(float(d.actuator_force[m.actuator("gripper").id])))
        for part in P.COMPONENTS:
            force = {"left": 0.0, "right": 0.0}
            other = False                       # any contact of the part with something other than a pad
            for i in range(d.ncon):
                con = d.contact[i]
                for g1, g2 in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                    if g2 in c.part_geoms[part]:
                        if g1 in pads:
                            mujoco.mj_contactForce(m, d, i, f6); force[pads[g1]] += abs(f6[0])
                        else:
                            other = True
            v = d.qvel[c.part_vadr[part]:c.part_vadr[part] + 3].copy()
            held = force["left"] > 1.0 and force["right"] > 1.0 and d.xpos[c.part_body[part]][2] > P.SURFACE_Z + 0.02
            free = held and not other           # carried in the air: only the pads touch it
            if free and part in prev_v:
                acc = float(np.linalg.norm(v - prev_v[part]) / CTRL_DT)
                peak["part_acc_mps2"][part] = max(peak["part_acc_mps2"].get(part, 0.0), acc)
            if held:
                peak["pad_force_n"][part] = max(peak["pad_force_n"].get(part, 0.0), min(force.values()))
            if free:
                prev_v[part] = v
            else:
                prev_v.pop(part, None)

    cell.frame_cb = cb
    for seed in range(a.episodes):
        run_episode(cell, np.random.default_rng(1000 + seed))
    peak["wrist_torque_p99_nm"] = {n: float(np.percentile(samples[n], 99)) for n in WRIST}
    peak["wrist_torque_median_nm"] = {n: float(np.median(samples[n])) for n in WRIST}
    peak["wrist_limit_nm"] = {n: float(m.actuator_forcerange[act[n], 1]) for n in WRIST}
    peak["episodes"] = a.episodes
    peak["note"] = ("Sim: peaks over all episodes; part acceleration from 50 Hz velocity differences while both pads "
                    "press on the part above the work surface and nothing else touches it; wrist torques are the joint servo torques")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "sim_loads.json"), "w") as f:
        json.dump(peak, f, indent=1)
    print(json.dumps(peak, indent=1))


if __name__ == "__main__":
    main()
