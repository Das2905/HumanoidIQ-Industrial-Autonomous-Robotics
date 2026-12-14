"""Closed-loop grasping environment for reinforcement learning (phase 6, Sim).

The custom gripper (same CAD, masses, pads and force-limited finger drive as on the G1) hangs from a floating base
with x, y, z and yaw position servos, pointing straight down above the conveyor belt. One part rests on the belt.
The policy starts at hover height above where the HEAD camera thinks the part is (true centre + 4 mm, up to 12 mm,
and a heading error for the long parts): the start the robot has without the extra wrist-camera look. From there it
must find the part with the wrist camera, line up, descend and decide when to close.

Every 0.1 s (10 Hz):
  observation  775 values: a 24 x 32 height map from the wrist depth camera (rendered at 48 x 64, averaged
               2 x 2; 0-60 mm above the belt scaled to 0-1), then 7 state values: TCP height above the belt, TCP lag (commanded minus actual height: something is in
                       the way), finger opening, left and right pad touching the part, yaw turned so far, time used
  action       4 values in [-1, 1]: move along the finger direction and across it (8 mm, in the gripper's frame,
               so the same way the wrist image turns), z (10 mm), turn (0.15 rad). When the commanded height reaches
               the lowest allowed TCP height (pads 2 mm above the belt), which is the grasp height of all five parts,
               the episode ends: the fingers close, the gripper lifts 6 cm, the grasp is judged. So the policy decides
               where to go down and when, not a separate "close" signal (with one, SAC never found a closing grasp:
               a random close almost always happens high above the part)
  reward       +10 if the part is held after the lift; -0.02 per step; shaping by the change of a potential
               (distance of the TCP to the true grasp point, heading error of long parts, height above the grasp
               height), which leaves the best policy unchanged (Ng et al. 1999)

Randomized per episode: part type and pose (up to 60 mm from the belt centre line, near the side guides), pad
friction 0.5-1.0, belt friction 0.4-0.8, part mass x0.8-1.25, light, depth noise.

    from rl.grasp_env import GraspEnv
"""
import os, sys
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from sim import scene as S  # noqa: E402
from sim.ik import down_pose_matrix  # noqa: E402

GEOM = P.part_geometry()
DT = 0.1                                  # s per policy step
T_MAX = 40                                # steps (4 s)
HOVER_Z = 0.88                            # as sim/pick_place.py
PAD_HALF = P.GRIPPER["pad_len"] / 2000
MIN_TCP_Z = P.SURFACE_Z + PAD_HALF + 0.002
MAX_OPEN = P.GRIPPER["max_opening"] / 1000
IMG_H, IMG_W = 48, 64
H_RANGE = 0.06                            # m of height mapped to 0-255
STEP_XY, STEP_Z, STEP_YAW = 0.008, 0.010, 0.15
BOX_XY = 0.05                             # m the policy may move away from its start


def wrap_half_pi(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


def gripper_to_world(yaw, u, v):
    """Horizontal move given along the finger direction (u) and across it (v) -> world x, y. The finger direction of
    down_pose_matrix(yaw) is (cos, sin); across it, the gripper z axis, (sin, -cos)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([u * c + v * s, u * s - v * c])


def world_to_gripper(yaw, dx, dy):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([dx * c + dy * s, dx * s - dy * c])


def build_spec():
    spec = mujoco.MjSpec()
    spec.modelname = "grasp_env"
    spec.compiler.alignfree = False
    for name in ["conveyor", "gripper_palm", "wrist_camera", "finger_left", "finger_right"]:
        S._mesh(spec, name)
        spec.mesh(name).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for name in P.COMPONENTS:
        S._mesh(spec, name)
        spec.mesh(name).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT
    for name in S.DEFECT_MESH.values():
        S._mesh(spec, name)
    spec.add_material(name="rust", specular=0.02, shininess=0.0, reflectance=0.0)
    S.add_environment(spec, head_cam=False)
    wb = spec.worldbody
    S.add_conveyor(spec, wb)
    S.add_components(spec, wb)
    # floating base: x, y, z slides and a yaw hinge, all position servos; its origin is the TCP
    base = wb.add_body(name="base", pos=[0, 0, 0])
    base.mass = 0.2; base.inertia = [1e-3, 1e-3, 1e-3]; base.explicitinertial = True
    for j, (typ, axis) in enumerate([(mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]), (mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                                     (mujoco.mjtJoint.mjJNT_SLIDE, [0, 0, 1]), (mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])]):
        base.add_joint(name=f"base_{'xyzw'[j]}", type=typ, axis=axis, armature=0.01)
    mat = down_pose_matrix(0.0)
    q = R.from_matrix(mat).as_quat()
    S.add_gripper(spec, parent=base, pos=list(-mat @ [P.tcp_offset_m(), 0, 0]), quat=[q[3], q[0], q[1], q[2]])
    for j, (kp, kv, f) in zip("xyzw", [(20000, 400, 150), (20000, 400, 150), (20000, 400, 60), (60, 2, 10)]):
        spec.add_actuator(name=f"base_{j}", target=f"base_{j}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                          gainprm=[kp] + [0] * 9, biasprm=[0, -kp, -kv] + [0] * 7, forcerange=[-f, f], forcelimited=1)
    return spec


class GraspEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, parts=tuple(P.COMPONENTS), start_noise=0.004, seed=None):
        super().__init__()
        self.spec_ = build_spec()
        self.m = self.spec_.compile(); self.d = mujoco.MjData(self.m)
        m = self.m
        self.parts = list(parts); self.start_noise = start_noise
        self.n_sub = int(round(DT / m.opt.timestep))
        self.base_q = [m.jnt_qposadr[m.joint(f"base_{j}").id] for j in "xyzw"]
        self.base_a = [m.actuator(f"base_{j}").id for j in "xyzw"]
        self.grip_a = m.actuator("gripper").id
        self.finger_q = [m.jnt_qposadr[m.joint(j).id] for j in S.GRIPPER_JOINTS]
        self.pads = {m.geom("pad_left").id: 0, m.geom("pad_right").id: 1}
        self.part_body = {n: m.body(n).id for n in P.COMPONENTS}
        self.part_q = {n: m.jnt_qposadr[m.joint(f"{n}_free").id] for n in P.COMPONENTS}
        self.part_v = {n: m.jnt_dofadr[m.joint(f"{n}_free").id] for n in P.COMPONENTS}
        self.part_geoms = {n: {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.part_body[n]} for n in P.COMPONENTS}
        self.belt = m.geom("belt").id
        self.mass0 = m.body_mass.copy(); self.inertia0 = m.body_inertia.copy()
        self.fric0 = m.geom_friction.copy(); self.light0 = m.light_diffuse.copy()
        self.cam = m.camera("wrist_cam").id
        self.renderer = mujoco.Renderer(m, IMG_H, IMG_W)
        self.renderer.enable_depth_rendering()
        self.opt = mujoco.MjvOption(); self.opt.sitegroup[:] = 0
        self.observation_space = spaces.Box(-5, 5, (IMG_H * IMG_W // 4 + 7,), np.float32)
        self.action_space = spaces.Box(-1, 1, (4,), np.float32)
        self.np_random = np.random.default_rng(seed)
        self.name = None

    # ---------------------------------------------------------------- simulation helpers
    def _part_pose(self):
        a = self.part_q[self.name]; q = self.d.qpos[a + 3:a + 7]
        return self.d.qpos[a:a + 3].copy(), R.from_quat([q[1], q[2], q[3], q[0]])

    def _tcp(self):
        return np.array([self.d.qpos[a] for a in self.base_q[:3]]), float(self.d.qpos[self.base_q[3]])

    def _sim(self, seconds, grip_from=None, grip_to=None, z_from=None, z_to=None):
        n = max(1, int(round(seconds / self.m.opt.timestep)))
        for k in range(1, n + 1):
            s = k / n
            if grip_to is not None:
                self.d.ctrl[self.grip_a] = grip_from + s * (grip_to - grip_from)
            if z_to is not None:
                self.d.ctrl[self.base_a[2]] = z_from + s * (z_to - z_from)
            mujoco.mj_step(self.m, self.d)

    def _pads_touching(self):
        t = [0.0, 0.0]; pg = self.part_geoms[self.name]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.pads and b in pg:
                    t[self.pads[a]] = 1.0
        return t

    def _opening(self):
        return float(sum(self.d.qpos[a] for a in self.finger_q))

    def _grasp_target(self):
        pos, rot = self._part_pose(); g = GEOM[self.name]
        gp = pos + rot.apply(g["grasp"])
        yaw_part = rot.as_euler("ZYX")[0]
        return gp, wrap_half_pi(yaw_part + np.pi / 2), max(gp[2], MIN_TCP_Z)

    def _potential(self):
        tcp, yaw = self._tcp(); gp, a_goal, z_goal = self._grasp_target()
        phi = -20.0 * np.hypot(*(tcp[:2] - gp[:2])) - 5.0 * max(0.0, tcp[2] - z_goal)
        if GEOM[self.name]["axis"] != "any":
            phi -= 0.5 * abs(wrap_half_pi(yaw - a_goal))
        return phi

    def _image(self):
        self.renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        depth = self.renderer.render()
        depth = depth + self.np_random.normal(0, 1, depth.shape) * 0.02 * depth ** 2
        cam_z = self.d.cam_xpos[self.cam][2]
        h = np.clip((cam_z - depth) - P.SURFACE_Z, 0, H_RANGE) / H_RANGE
        return h.reshape(IMG_H // 2, 2, IMG_W // 2, 2).mean((1, 3)).astype(np.float32)     # 24 x 32

    def _obs(self):
        tcp, yaw = self._tcp()
        pads = self._pads_touching()
        state = np.array([(tcp[2] - P.SURFACE_Z) * 10, (self.cmd[2] - tcp[2]) * 100, self._opening() / MAX_OPEN,
                          pads[0], pads[1], (yaw - self.yaw0) / np.pi, self.t / T_MAX], np.float32)
        return np.concatenate([self._image().ravel(), state])

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        rng = self.np_random; m, d = self.m, self.d
        options = options or {}
        mujoco.mj_resetData(m, d)
        for n, p in S.PARK.items():
            a = self.part_q[n]; d.qpos[a:a + 3] = p; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.name = options.get("part") or self.parts[rng.integers(len(self.parts))]
        # domain randomization
        m.body_mass[:] = self.mass0; m.body_inertia[:] = self.inertia0; m.geom_friction[:] = self.fric0
        b = self.part_body[self.name]; s = rng.uniform(0.8, 1.25)
        m.body_mass[b] *= s; m.body_inertia[b] *= s
        for g in self.pads:
            m.geom_friction[g, 0] = rng.uniform(0.5, 1.0)
        m.geom_friction[self.belt, 0] = rng.uniform(0.4, 0.8)
        m.light_diffuse[:] = self.light0 * rng.uniform(0.7, 1.3, (m.nlight, 1))
        # the part, settled on the belt; the gripper parked high and open
        x = P.CONV["centre_x"] + options.get("dx", rng.uniform(-0.06, 0.06))
        y = P.conveyor_centre_y() - P.CONV["length"] / 2000 + 0.078 + rng.uniform(-0.02, 0.06)
        a = self.part_q[self.name]
        d.qpos[a:a + 3] = [x, y, P.SURFACE_Z + GEOM[self.name]["half_h"] + 0.002]
        qz = R.from_euler("z", rng.uniform(-np.pi, np.pi)).as_quat(); d.qpos[a + 3:a + 7] = [qz[3], *qz[:3]]
        for j, v in zip(self.base_q, [x, y, 1.0, 0.0]):
            d.qpos[j] = v
        for j, v in zip(self.base_a, [x, y, 1.0, 0.0]):
            d.ctrl[j] = v
        w = min(GEOM[self.name]["width"] + 0.03, MAX_OPEN) / 2
        for j in self.finger_q:
            d.qpos[j] = w
        d.ctrl[self.grip_a] = w
        mujoco.mj_forward(m, d)
        self._sim(0.3)
        # start: hover above the head camera's estimate, fingers set as the scripted planner would
        gp, a_goal, _ = self._grasp_target()
        err = np.clip(rng.normal(0, self.start_noise, 2), -3 * self.start_noise, 3 * self.start_noise)
        start = gp[:2] + options.get("start_err", err)
        if GEOM[self.name]["axis"] == "any":
            yaw0 = 0.0
        else:
            yaw0 = wrap_half_pi(a_goal + rng.normal(0, np.radians(3)))
        self.cmd = np.array([start[0], start[1], HOVER_Z, yaw0])
        for j, v in zip(self.base_q, self.cmd):
            d.qpos[j] = v
        for j, v in zip(self.base_a, self.cmd):
            d.ctrl[j] = v
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        self._sim(0.1)
        self.start = self.cmd.copy(); self.yaw0 = yaw0; self.t = 0
        self.part0 = self._part_pose()[0]
        self.phi = self._potential()
        return self._obs(), dict(part=self.name)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.t += 1
        dxy = gripper_to_world(self.cmd[3], a[0], a[1]) * STEP_XY
        self.cmd[0] = np.clip(self.cmd[0] + dxy[0], self.start[0] - BOX_XY, self.start[0] + BOX_XY)
        self.cmd[1] = np.clip(self.cmd[1] + dxy[1], self.start[1] - BOX_XY, self.start[1] + BOX_XY)
        self.cmd[2] = np.clip(self.cmd[2] + a[2] * STEP_Z, MIN_TCP_Z, HOVER_Z)
        self.cmd[3] = self.cmd[3] + a[3] * STEP_YAW
        for j, v in zip(self.base_a, self.cmd):
            self.d.ctrl[j] = v
        self._sim(DT)
        if self.cmd[2] <= MIN_TCP_Z + 1e-6:                                 # down at grasp height: close, lift, judge
            return self._finish()
        phi = self._potential()
        r = -0.02 + (phi - self.phi); self.phi = phi
        truncated = self.t >= T_MAX
        return self._obs(), float(r), False, truncated, dict(part=self.name, success=False)

    def _finish(self):
        w0 = float(self.d.ctrl[self.grip_a])
        self._sim(0.5, grip_from=w0, grip_to=-0.01)                        # close at the force limit
        z0 = float(self.d.ctrl[self.base_a[2]])
        self._sim(0.6, z_from=z0, z_to=z0 + 0.06)                          # lift 6 cm
        self._sim(0.3)
        pos, _ = self._part_pose()
        pads = self._pads_touching()
        held = (pos[2] > P.SURFACE_Z + GEOM[self.name]["half_h"] + 0.04 and sum(pads) == 2
                and self._opening() > 0.5 * GEOM[self.name]["width"])
        phi = self._potential()
        r = (10.0 if held else 0.0) + (phi - self.phi)
        return self._obs(), float(r), True, False, dict(part=self.name, success=bool(held))


    def expert_action(self, noise=0.1):
        """Demonstration for the replay buffer: the scripted grasp with the true pose (privileged), with some action
        noise while it moves, so the demonstrations cover more than one path."""
        gp, a_goal, z_goal = self._grasp_target()
        a = np.zeros(5)
        a[:2] = np.clip(world_to_gripper(self.cmd[3], *(gp[:2] - self.cmd[:2])) / STEP_XY, -1, 1)
        yaw_err = wrap_half_pi(a_goal - self.cmd[3]) if GEOM[self.name]["axis"] != "any" else 0.0
        a[3] = np.clip(yaw_err / STEP_YAW, -1, 1)
        aligned = np.hypot(*(gp[:2] - self.cmd[:2])) < 0.0015 and abs(yaw_err) < np.radians(2)
        if aligned:                                                         # lined up: go down (and close there)
            a[2] = np.clip((MIN_TCP_Z - self.cmd[2]) / STEP_Z, -1, 1)
        else:                                                               # not yet: down to 3 cm above, no lower
            a[2] = np.clip(min(0.0, MIN_TCP_Z + 0.03 - self.cmd[2]) / STEP_Z, -1, 1)
            a[:2] = np.clip(a[:2] + self.np_random.normal(0, noise, 2), -1, 1)
            a[3] = np.clip(a[3] + self.np_random.normal(0, noise), -1, 1)
        return a[:4].astype(np.float32)


# ---------------------------------------------------------------- scripted baselines
def scripted_action(env, use_truth=False):
    """The milestone-1 grasp as a policy: go straight down above the start (or, with use_truth, above the true grasp
    point) to the grasp height, then close."""
    tcp, yaw = env._tcp(); gp, a_goal, z_goal = env._grasp_target()
    tgt = gp[:2] if use_truth else env.start[:2]
    a = np.zeros(5)
    a[:2] = np.clip(world_to_gripper(env.cmd[3], *(tgt - env.cmd[:2])) / STEP_XY, -1, 1)
    if use_truth and GEOM[env.name]["axis"] != "any":
        a[3] = np.clip(wrap_half_pi(a_goal - env.cmd[3]) / STEP_YAW, -1, 1)
    a[2] = np.clip((MIN_TCP_Z - env.cmd[2]) / STEP_Z, -1, 1)              # straight down: closes at the bottom
    return a[:4]
