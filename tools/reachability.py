"""Reachability of the G1's right gripper (Sim): samples the waist (3 joints) and right arm (7 joints) within their
limits, with the pelvis fixed at standing height, and records where the gripper's tool point (TCP) can be with the
gripper pointing straight down (top-down grasp) or level (side grasp). Used to place the conveyor, rack, inspection
table and rejection bin. Writes results/reachability.png and results/reachability.txt.

    uv run python tools/reachability.py [--tcp 0.1415] [--n 400000]     (default TCP: from cad/params.py)
"""
import argparse, os, sys
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as PR  # noqa: E402
from sim.g1 import ARM_CHAIN as JOINTS, HAND_MOUNT_X, WRIST_BODY, g1_fixed_spec  # noqa: E402


def load(tcp):
    spec = g1_fixed_spec()
    spec.body(WRIST_BODY).add_site(name="tcp", pos=[tcp, 0, 0])
    return spec.compile()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tcp", type=float, default=HAND_MOUNT_X + PR.tcp_offset_m()); ap.add_argument("--n", type=int, default=400000)
    a = ap.parse_args()
    m = load(a.tcp); d = mujoco.MjData(m)
    jid = [m.joint(j).id for j in JOINTS]; adr = [m.jnt_qposadr[j] for j in jid]
    lo = np.array([m.jnt_range[j][0] for j in jid]); hi = np.array([m.jnt_range[j][1] for j in jid])
    sid = m.site("tcp").id
    rng = np.random.default_rng(0)
    P = np.zeros((a.n, 3)); AX = np.zeros((a.n, 3))
    for i in range(a.n):
        d.qpos[adr] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        P[i] = d.site_xpos[sid]; AX[i] = d.site_xmat[sid].reshape(3, 3)[:, 0]    # gripper approach axis = site x
    down = AX[:, 2] < -0.95; level = np.abs(AX[:, 2]) < 0.15
    sh = d.xpos[m.body("right_shoulder_pitch_link").id]
    lines = [f"G1 right-gripper reachability (Sim): {a.n} random waist + arm configurations, pelvis fixed at 0.793 m,",
             f"TCP {a.tcp:.3f} m beyond the wrist yaw joint along the gripper axis; right shoulder at z {sh[2]:.3f} m", ""]
    for name, mask in (("top-down (axis within 18 deg of vertical)", down), ("level (axis within 9 deg of horizontal)", level)):
        Q = P[mask]
        lines.append(f"{name}: {mask.sum()} samples")
        for z0 in np.arange(0.60, 1.21, 0.05):
            sl = Q[np.abs(Q[:, 2] - z0) < 0.025]
            if len(sl) < 20:
                continue
            r = np.hypot(sl[:, 0], sl[:, 1])
            front = sl[(sl[:, 0] > 0) & (np.abs(sl[:, 1] + 0.15) < 0.10)]   # in front of the right shoulder
            fx = f"x {front[:, 0].min():.2f}..{front[:, 0].max():.2f}" if len(front) else "x -"
            lines.append(f"  z {z0:.2f} m: {len(sl):6d} samples, radius from body axis {np.percentile(r, 5):.2f}..{np.percentile(r, 95):.2f} m, "
                         f"in front of right shoulder {fx}")
        lines.append("")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "reachability.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for k, (name, mask, col) in enumerate((("top-down grasp", down, "tab:blue"), ("level grasp", level, "tab:orange"))):
        Q = P[mask]
        band = Q[np.abs(Q[:, 2] - 0.85) < 0.05]
        ax[0].scatter(band[:, 0], band[:, 1], s=1, alpha=0.3, c=col, label=f"{name}, z 0.80-0.90 m")
        ax[1].scatter(np.hypot(Q[:, 0], Q[:, 1]), Q[:, 2], s=1, alpha=0.15, c=col, label=name)
    ax[0].plot(0, 0, "k+", ms=15); ax[0].set_aspect("equal"); ax[0].set_xlabel("x forward [m]"); ax[0].set_ylabel("y left [m]")
    ax[0].set_title("Top view, TCP height 0.80-0.90 m"); ax[0].legend(markerscale=10, loc="upper left")
    ax[1].set_xlabel("distance from the body axis [m]"); ax[1].set_ylabel("TCP height [m]"); ax[1].set_title("Side view, all heights")
    ax[1].legend(markerscale=10)
    for x in ax: x.grid(alpha=0.3)
    fig.suptitle("Unitree G1 right gripper reachability (Sim), pelvis fixed at standing height")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "reachability.png"), dpi=110)


if __name__ == "__main__":
    main()
