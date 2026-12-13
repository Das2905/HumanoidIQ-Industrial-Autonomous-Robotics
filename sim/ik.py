"""Inverse kinematics for the G1's right arm and waist (10 joints) to a 6-D gripper pose.

Damped least squares on the MuJoCo site Jacobian of the gripper TCP, weighted so the waist moves less than the arm,
with a null-space pull towards a comfortable posture and the joint limits enforced at every iteration. It runs on its
own MjData, so solving never disturbs the simulation.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from sim.g1 import ARM_CHAIN, WAIST


def down_pose_matrix(finger_angle):
    """Gripper rotation pointing straight down, fingers closing along the horizontal direction `finger_angle` (rad).
    Gripper frame: x along the gripper axis, y along finger travel."""
    x = np.array([0.0, 0.0, -1.0]); y = np.array([np.cos(finger_angle), np.sin(finger_angle), 0.0])
    return np.column_stack([x, y, np.cross(x, y)])


class ArmIK:
    def __init__(self, model, site="tcp", chain=ARM_CHAIN, waist_weight=4.0, rot_weight=0.35):
        self.m = model; self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        jids = [model.joint(n).id for n in chain]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0] + 0.02; self.hi = model.jnt_range[jids, 1] - 0.02
        self.w = np.array([waist_weight if n in WAIST else 1.0 for n in chain])      # joint cost
        self.rot_weight = rot_weight                                                 # metres per radian of orientation error
        self.q_rest = None
        self.jp = np.zeros((3, model.nv)); self.jr = np.zeros((3, model.nv))
        # bodies that move with the right arm (shoulder outwards, gripper and fingers included)
        root = model.body("right_shoulder_pitch_link").id
        self.arm_bodies = set()
        for b in range(model.nbody):
            a = b
            while a > 0 and a != root:
                a = model.body_parentid[a]
            if a == root:
                self.arm_bodies.add(b)

    def fk(self, qfull, q=None):
        self.d.qpos[:] = qfull
        if q is not None:
            self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def collides(self, qfull, q, ignore=()):
        """True if, at joint values q, the arm or gripper touches the robot's own body, the workstation or a part
        (except the bodies in `ignore`, e.g. the part being grasped). Contacts inside the arm are left to MuJoCo."""
        self.d.qpos[:] = qfull; self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1 = self.m.geom_bodyid[c.geom1]; b2 = self.m.geom_bodyid[c.geom2]
            in1 = b1 in self.arm_bodies; in2 = b2 in self.arm_bodies
            if in1 != in2 and (b2 if in1 else b1) not in ignore:
                return True
        return False

    def path_free(self, qfull, q0, q1, n=12, ignore=()):
        """Straight joint-space path from q0 to q1 checked at n points."""
        return not any(self.collides(qfull, q0 + (k / n) * (q1 - q0), ignore) for k in range(1, n + 1))

    def error(self, pos, mat, tpos, tmat):
        ep = tpos - pos
        er = R.from_matrix(tmat @ mat.T).as_rotvec()
        return ep, er

    def solve(self, qfull, tpos, tmat, q0=None, iters=200, tol_p=5e-4, tol_r=5e-3, damping=0.02, null_gain=0.05):
        """Returns (q_chain, position error m, rotation error rad). qfull: the full qpos the other joints are taken from."""
        q = (qfull[self.qadr] if q0 is None else q0).copy()
        rest = self.q_rest if self.q_rest is not None else q.copy()
        Winv = np.diag(1.0 / self.w)
        for _ in range(iters):
            pos, mat = self.fk(qfull, q)
            ep, er = self.error(pos, mat, tpos, tmat)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.vadr], self.rot_weight * self.jr[:, self.vadr]])
            e = np.concatenate([ep, self.rot_weight * er])
            JW = J @ Winv
            A = JW @ J.T + damping ** 2 * np.eye(6)
            dq = JW.T @ np.linalg.solve(A, e)
            N = np.eye(len(q)) - Winv @ J.T @ np.linalg.solve(A, J)                   # null-space projector
            dq += N @ (null_gain * (rest - q))
            step = np.max(np.abs(dq))
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lo, self.hi)
        pos, mat = self.fk(qfull, q)
        ep, er = self.error(pos, mat, tpos, tmat)
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
