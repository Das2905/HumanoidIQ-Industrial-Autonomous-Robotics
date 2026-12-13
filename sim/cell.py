"""The running workcell: simulation stepping, joint control of the G1, the gripper, the conveyor and its light barrier.

Control: every 20 ms (50 Hz) the task layer sets a 10-joint target for the waist and right arm and a finger opening.
The G1's joint position servos (Menagerie gains, kp 500) track the target with a gravity feed-forward term: the joint
torque gravity needs is added to the target as tau_g / kp, the way a real joint controller adds a model-based
feed-forward torque. MuJoCo's position actuator damps the absolute joint velocity (-kv*qdot), which would brake every
commanded motion; a real joint controller damps the velocity error kd*(qdot_des - qdot), so the commanded joint velocity
is fed forward as kv*qdot_des / kp, and the 50 Hz target is interpolated linearly over the physics sub-steps.

Conveyor: modelled kinematically. While the belt runs, every part lying on it is moved along -y at belt speed. A light
barrier (a ray across the belt, 6 mm above it) stops the belt when a part breaks it, as a real indexing conveyor does.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp

from cad import params as P
from sim.scene import build, reset, GRIPPER_JOINTS
from sim.g1 import ARM_CHAIN
from sim.ik import ArmIK
from sim.defects import Defects

CTRL_DT = 0.02
FINGER_SPEED = P.GRIPPER["finger_speed"] / 1000   # m/s per finger (the gripper's set closing/opening speed)


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class Cell:
    def __init__(self):
        self.spec, self.m = build()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.n_sub = int(round(CTRL_DT / m.opt.timestep))
        self.ik = ArmIK(m)
        self.chain_qadr = self.ik.qadr; self.chain_vadr = self.ik.vadr
        joint_to_act = {m.actuator_trnid[i, 0]: i for i in range(m.nu)}
        self.chain_act = np.array([joint_to_act[m.joint(n).id] for n in ARM_CHAIN])
        self.kp = m.actuator_gainprm[self.chain_act, 0].copy()
        self.kv = -m.actuator_biasprm[self.chain_act, 2].copy()             # servo damping (biasprm = [0, -kp, -kv])
        self.finger_act = [m.actuator("gripper").id]                        # one drive, both fingers coupled
        self.finger_qadr = [m.jnt_qposadr[m.joint(j).id] for j in GRIPPER_JOINTS]
        self.pad_geoms = {m.geom("pad_left").id, m.geom("pad_right").id}
        self.part_body = {n: m.body(n).id for n in P.COMPONENTS}
        self.part_qadr = {n: m.jnt_qposadr[m.joint(f"{n}_free").id] for n in P.COMPONENTS}
        self.part_vadr = {n: m.jnt_dofadr[m.joint(f"{n}_free").id] for n in P.COMPONENTS}
        self.part_geoms = {n: {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.part_body[n]} for n in P.COMPONENTS}
        c = P.CONV
        self.belt_cy = P.conveyor_centre_y(); self.belt_half_l = c["length"] / 2000; self.belt_half_w = c["belt_width"] / 2000
        self.barrier_y = self.belt_cy - self.belt_half_l + 0.008 + 0.07
        self.belt_geom = m.geom("belt").id
        self.belt_dir = 1                                                   # -1: running in reverse (recovery)
        self.belt_mu = float(m.geom_friction[self.belt_geom, 0])
        rng = np.random.default_rng(0)                                      # fixed, so runs are repeatable
        self.random_seeds = [rng.uniform(self.ik.lo, self.ik.hi) * np.r_[0.3, 0.3, 0.3, [0.8] * 7] for _ in range(8)]
        self.q_ready = None
        self.frame_cb = None
        self.defects = Defects(m)                                           # phase 5: defective look per part
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        """Standing pose, parts parked; the right arm in its ready posture once that is known (see start_episode)."""
        self.defects.clear()
        reset(self.m, self.d)
        self.t = 0.0
        self.q_stand = self.d.qpos[self.chain_qadr].copy()                  # standing posture (Menagerie keyframe)
        if self.q_ready is not None:
            self.d.qpos[self.chain_qadr] = self.q_ready
            self.d.ctrl[self.chain_act] = self.q_ready
            mujoco.mj_forward(self.m, self.d)
        self.q_cmd = self.d.qpos[self.chain_qadr].copy()
        self.q_prev = self.q_cmd.copy()                                     # target of the previous control step
        self.ik.q_rest = self.q_ready
        self.grip_cmd = P.GRIPPER["max_opening"] / 2000                      # set point the fingers ramp to
        self.grip_ref = self.grip_cmd                                        # ramped reference sent to the servo
        self.belt_on = False; self.set_belt(False)
        self.on_belt = set()
        self.events = []
        self.phase = ""                                                     # task step, for captions only

    def log(self, msg):
        self.events.append((round(self.t, 2), msg))

    def part_pose(self, name):
        a = self.part_qadr[name]
        q = self.d.qpos[a + 3:a + 7]
        return self.d.qpos[a:a + 3].copy(), R.from_quat([q[1], q[2], q[3], q[0]])

    def place_part(self, name, pos, yaw):
        a = self.part_qadr[name]; v = self.part_vadr[name]
        self.d.qpos[a:a + 3] = pos
        qx = R.from_euler("z", yaw).as_quat()
        self.d.qpos[a + 3:a + 7] = [qx[3], qx[0], qx[1], qx[2]]
        self.d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    def tcp(self):
        s = self.m.site("tcp").id
        return self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()

    def cmd_tcp(self):
        """TCP pose of the commanded joint target (what the task layer plans from)."""
        return self.ik.fk(self.d.qpos, self.q_cmd)

    def finger_opening(self):
        return float(sum(self.d.qpos[a] for a in self.finger_qadr))

    # ------------------------------------------------------------ physics robustness (Sim)
    PHYSICS_RANGES = dict(                       # factor ranges on the nominal model, drawn uniformly per episode
        pad_mu=(0.75, 1.25),                     # rubber pads 0.6-1.0 (typical dry range on steel/aluminium)
        part_mu=(0.67, 1.33),                    # parts 0.4-0.8
        belt_mu=(0.67, 1.33),                    # belt 0.4-0.8
        fixture_mu=(0.67, 1.33),                 # rack, guides, end stop, bin 0.4-0.8
        part_mass=(0.85, 1.15),                  # +-15 % (material, machining)
        contact_soft=(0.5, 2.0),                 # contact time constant x0.5-2 (stiffer / softer contacts)
    )

    def randomize_physics(self, rng, ranges=None):
        """Scale friction, part masses and contact softness by factors drawn from `ranges` (default PHYSICS_RANGES);
        returns the factors. Always starts from the nominal model, so episodes do not compound. With rng None the
        nominal model is restored. Call it between episodes, before the reset: mj_setConst (needed after a mass
        change) uses the data as scratch space."""
        m = self.m
        if getattr(self, "_nominal", None) is None:
            col = np.array([m.geom_contype[g] or m.geom_conaffinity[g] for g in range(m.ngeom)], bool)
            parts = set().union(*self.part_geoms.values())
            self._phys_sets = dict(
                pad=sorted(self.pad_geoms),
                part=sorted(g for g in parts if col[g]),
                fixture=[g for g in range(m.ngeom) if col[g] and m.geom_bodyid[g] != 0 and g not in parts
                         and g not in self.pad_geoms and g != self.belt_geom
                         and m.body(m.geom_bodyid[g]).name in ("rack", "conveyor", "bin")])
            self._nominal = dict(friction=m.geom_friction.copy(), solref=m.geom_solref.copy(),
                                 mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), belt_mu=self.belt_mu)
        n = self._nominal
        m.geom_friction[:] = n["friction"]; m.geom_solref[:] = n["solref"]
        m.body_mass[:] = n["mass"]; m.body_inertia[:] = n["inertia"]; self.belt_mu = n["belt_mu"]
        if rng is None:
            self.set_belt(self.belt_on)
            if getattr(self, "_phys_changed", False):
                mujoco.mj_setConst(m, self.d); self._phys_changed = False
            return {}
        r = ranges or self.PHYSICS_RANGES
        f = {k: float(rng.uniform(*v)) for k, v in r.items()}
        S = self._phys_sets
        m.geom_friction[S["pad"], 0] *= f["pad_mu"]
        m.geom_friction[S["part"], 0] *= f["part_mu"]
        m.geom_friction[S["fixture"], 0] *= f["fixture_mu"]
        self.belt_mu = n["belt_mu"] * f["belt_mu"]
        self.set_belt(self.belt_on)
        for b in self.part_body.values():
            m.body_mass[b] *= f["part_mass"]; m.body_inertia[b] *= f["part_mass"]
        mujoco.mj_setConst(m, self.d)                                       # derived constants (inverse weights)
        self._phys_changed = True
        soft = S["pad"] + S["part"]                                         # every part contact involves one of these
        m.geom_solref[soft, 0] = np.maximum(n["solref"][soft, 0] * f["contact_soft"], 2 * m.opt.timestep)
        return f

    def pad_forces(self):
        """Simulated force sensors behind the two pads (e.g. a thin-film force sensor under each rubber pad): the
        normal force pressing on each pad, from whatever touches it. Does not know which object that is."""
        f6 = np.zeros(6); out = {g: 0.0 for g in self.pad_geoms}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.pad_geoms and b not in self.pad_geoms:
                    mujoco.mj_contactForce(self.m, self.d, i, f6)
                    out[a] += abs(f6[0])
        return sorted(out.values())

    def pads_touching(self, name):
        touching = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.pad_geoms and b in self.part_geoms[name]:
                    touching.add(a)
        return len(touching)

    # ------------------------------------------------------------ conveyor
    def barrier_broken(self):
        geomgroup = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)            # collision geoms only
        start = np.array([P.CONV["centre_x"] - self.belt_half_w + 0.001, self.barrier_y, P.SURFACE_Z + 0.006])
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(self.m, self.d, start, np.array([1.0, 0, 0]), geomgroup, 0, -1, gid)
        return 0 <= dist < 2 * self.belt_half_w - 0.002

    def set_belt(self, on):
        """Running, the belt carries the parts at belt speed (no slip, so its contact is frictionless); stopped, it
        holds them with its normal friction."""
        if self.belt_on and not on:                      # parts ride the belt without slip: they stop with it
            for n in getattr(self, "on_belt", ()):
                v = self.part_vadr[n]
                self.d.qvel[v:v + 6] = 0.0
        self.belt_on = on
        self.m.geom_friction[self.belt_geom, 0] = 0.0 if on else self.belt_mu

    def _drive_belt(self):
        if not self.belt_on:
            return
        for n in self.on_belt:
            p = self.d.qpos[self.part_qadr[n]:self.part_qadr[n] + 3]
            on = (abs(p[0] - P.CONV["centre_x"]) < self.belt_half_w and abs(p[1] - self.belt_cy) < self.belt_half_l
                  and p[2] < P.SURFACE_Z + 0.03)
            if on:
                v = self.part_vadr[n]
                self.d.qvel[v:v + 2] = [0.0, -P.CONV["speed"] * self.belt_dir]
                self.d.qvel[v + 3:v + 6] *= 0.9                                # no spin on the belt

    # ------------------------------------------------------------ stepping
    def step(self):
        m, d = self.m, self.d
        qd_des = (self.q_cmd - self.q_prev) / CTRL_DT
        for i in range(self.n_sub):
            self._drive_belt()
            q_des = self.q_prev + (i + 1) / self.n_sub * (self.q_cmd - self.q_prev)
            d.ctrl[self.chain_act] = q_des + (d.qfrc_bias[self.chain_vadr] + self.kv * qd_des) / self.kp
            step = FINGER_SPEED * m.opt.timestep
            self.grip_ref += float(np.clip(self.grip_cmd - self.grip_ref, -step, step))
            for a in self.finger_act:
                d.ctrl[a] = self.grip_ref
            mujoco.mj_step(m, d)
        self.q_prev = self.q_cmd.copy()
        self.t += CTRL_DT
        if self.belt_on and self.belt_dir > 0 and self.barrier_broken():
            self.set_belt(False)
            self.log("light barrier: belt stopped")
        if self.frame_cb:
            self.frame_cb(self)

    def wait(self, seconds):
        for _ in range(int(round(seconds / CTRL_DT))):
            self.step()

    def run_belt_back(self, distance):
        """Recovery: run the belt in reverse for `distance` metres (the light barrier does not stop it), then stop."""
        self.belt_dir = -1; self.set_belt(True)
        for _ in range(int(round(distance / P.CONV["speed"] / CTRL_DT))):
            self.step()
        self.set_belt(False); self.belt_dir = 1

    def run_belt_until_barrier(self, timeout=15.0):
        self.set_belt(True)
        for _ in range(int(timeout / CTRL_DT)):
            self.step()
            if not self.belt_on:
                return True
        self.set_belt(False)
        return False

    # ------------------------------------------------------------ motion
    def plan_ik(self, pos, mat, q0=None, ignore=()):
        """Collision-aware multi-start IK for a goal pose. Seeds: the current command (or q0), the ready posture, the
        standing posture, then fixed random postures if none of those works. Among the solutions that reach the pose
        without touching the body or the workstation, the one nearest the current command (weighted joint distance)."""
        ref = self.q_cmd if q0 is None else q0
        pos = np.asarray(pos, float)
        seeds = [ref] + [q for q in (self.ik.q_rest, self.q_stand) if q is not None]
        sols = []
        for group in (seeds, self.random_seeds):
            for q in group:
                sol = self.ik.solve(self.d.qpos, pos, mat, q0=q)
                sols.append(sol)
                if sol[1] < 0.001 and sol[2] < 0.01 and not self.ik.collides(self.d.qpos, sol[0], ignore):
                    sols[-1] = sol + (True,)
            good = [s for s in sols if len(s) == 4]
            if good:
                return min(good, key=lambda s: float(np.sum(self.ik.w * (s[0] - ref) ** 2)))[:3]
        return (sols[0][0], max(sols[0][1], 1.0), sols[0][2])           # reported as unreachable

    def plan_linear(self, pos, mat, duration, q_start=None, tol=0.003, ignore=(), q_goal=None):
        """Dry run of a straight-line TCP motion with min-jerk timing: joint targets for every control step, IK warm-
        started along the path (so the arm never jumps configuration). With q_goal (an IK solution at the end pose)
        the path is guided into that arm configuration: each step's seed moves part of the way towards it and the null
        space pulls towards it, so the arm can change configuration while the TCP stays on the line. None if IK cannot
        follow, a joint would jump, or the end pose collides."""
        q = (self.q_cmd if q_start is None else q_start).copy()
        p0, m0 = self.ik.fk(self.d.qpos, q)
        rots = Slerp([0, 1], R.from_matrix([m0, mat]))
        n = max(1, int(round(duration / CTRL_DT)))
        qs = []
        prev = q.copy()                                 # the first step is checked against the start posture too
        rest = self.ik.q_rest
        if q_goal is not None:
            self.ik.q_rest = q_goal                     # the null space pulls towards the goal configuration
        try:
            for k in range(1, n + 1):
                s = min_jerk(k / n)
                seed = q if q_goal is None else q + (q_goal - q) / (n - k + 1)
                q, ep, er = self.ik.solve(self.d.qpos, p0 + s * (np.asarray(pos) - p0), rots(s).as_matrix(), q0=seed,
                                          null_gain=0.05 if q_goal is None else 0.3)
                if ep > tol or er > 0.05 or np.max(np.abs(q - prev)) > 0.15:
                    return None
                qs.append(q)
                prev = q
        finally:
            self.ik.q_rest = rest
        if self.ik.collides(self.d.qpos, qs[-1], ignore):
            return None
        return qs

    def follow(self, qs):
        for q in qs:
            self.q_cmd = q
            self.step()

    def move_linear(self, pos, mat, duration, tol=0.003):
        """Straight-line TCP motion; if IK cannot follow the whole path it is not started. Returns success."""
        qs = self.plan_linear(pos, mat, duration, tol=tol, ignore=set(self.part_body.values()))
        if qs is None:
            return False
        self.follow(qs)
        return True

    def move_joint(self, q_goal, duration):
        q0 = self.q_cmd.copy(); n = max(1, int(round(duration / CTRL_DT)))
        for k in range(1, n + 1):
            self.q_cmd = q0 + min_jerk(k / n) * (q_goal - q0)
            self.step()

    def set_gripper(self, opening_m, duration=0.4):
        """Command a finger opening; the fingers travel at FINGER_SPEED. Waits `duration` or, if longer, until the
        ramped reference has arrived (with a part between the pads the servo then squeezes at its force limit)."""
        if opening_m < P.GRIPPER["min_opening"] / 1000:
            self.grip_cmd = -0.01                       # "close": set point below the stop, the servo squeezes
        else:
            self.grip_cmd = float(min(opening_m / 2, P.GRIPPER["max_opening"] / 2000))
        travel = abs(max(self.grip_cmd, P.GRIPPER["min_opening"] / 2000) - self.grip_ref) / FINGER_SPEED
        self.wait(max(duration, travel + 0.1) if duration > 0 else 0.0)
