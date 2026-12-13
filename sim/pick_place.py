"""Conventional pick-and-place (milestone 1): conveyor -> storage rack, one compartment per part type.

The part's pose comes from the simulator (ground truth; the vision phase replaces it with the camera estimate), and the
optional `pose_noise` adds a perception-like error. Per part:

  spawn on the belt -> belt runs until the light barrier -> grasp planning (finger angle, height, IK check)
  -> above -> down -> close -> grip check -> lift -> over the slot -> down -> open -> up -> ready

The result of every attempt is one of: placed (in the right compartment), wrong_slot, dropped, grasp_miss,
belt_timeout, not_settled, ik_fail_pick, ik_fail_place.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from cad import params as P
from sim.ik import down_pose_matrix

GEOM = P.part_geometry()
HOVER_Z = 0.88                      # TCP height above the work surfaces: a held part's lowest point clears the
                                    # 45 mm rack walls (top 0.825 m) by 3.7 cm
READY = (np.array([0.25, -0.20, HOVER_Z]), np.pi / 4)   # between the pick zone and the rack; chosen because
                                    # straight top-down moves from it reach every pick point and rack slot
PAD_HALF = P.GRIPPER["pad_len"] / 2000
MIN_TCP_Z = P.SURFACE_Z + PAD_HALF + 0.002      # pads stay 2 mm above the belt or the rack floor
MAX_OPEN = P.GRIPPER["max_opening"] / 1000
TRANSFER_S = 1.6                    # s for the loaded straight-line transfer from the belt to the rack
PERCEPTION_S = 0.1                  # s for one RGB-D frame and the estimate on the robot's computer (ASSUMED)
SETTLE = 0.25                       # s for the joint servos to settle before the fingers close or open


def wrap_half_pi(a):
    """Angle modulo pi (a two-finger grasp is symmetric), in [-pi/2, pi/2)."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def spawn_on_belt(cell, name, rng):
    x = P.CONV["centre_x"] + rng.uniform(-0.035, 0.035)
    y = rng.uniform(0.22, 0.40)
    yaw = rng.uniform(-np.pi, np.pi)
    cell.place_part(name, [x, y, P.SURFACE_Z + GEOM[name]["half_h"] + 0.004], yaw)
    cell.on_belt.add(name)
    return x, y, yaw


def choose_grasp(cell, name, pose_noise, rng, est=None):
    """TCP position and finger angle for a top-down grasp, chosen among symmetric candidates by IK cost. The part
    pose is the simulator's (milestone 1) or, with `est`, the camera estimate (class, centre, heading)."""
    if est is None:
        pos, rot = cell.part_pose(name)
        g = GEOM[name]
        yaw = rot.as_euler("ZYX")[0]                                    # heading (intrinsic z-y-x)
    else:
        pos, yaw, g = np.asarray(est["pos"], float), est["yaw"], GEOM[est["name"]]
        rot = R.from_euler("z", yaw)
    grasp = pos + rot.apply(g["grasp"])
    if pose_noise:
        grasp[:2] += rng.normal(0, pose_noise[0], 2); yaw += rng.normal(0, pose_noise[1])
    if g["axis"] == "any":
        cands = np.radians(np.arange(-90, 90, 30))
    else:
        a = wrap_half_pi(yaw + np.pi / 2)                                   # fingers close along the part's y axis
        cands = [a, a + np.pi]
    tcp = np.array([grasp[0], grasp[1], max(grasp[2], MIN_TCP_Z)])
    return best_pose(cell, tcp, cands, ignore={cell.part_body[name]})


def best_pose(cell, tcp, cands, z_above=HOVER_Z, ignore=()):
    """Among finger-angle candidates, the one whose hover and grasp poses both solve without collisions and whose
    joint path from the current posture to the hover pose is free, with the least joint motion."""
    best = None
    for ang in cands:
        mat = down_pose_matrix(ang)
        q_hi, ep1, er1 = cell.plan_ik([tcp[0], tcp[1], z_above], mat)                # must not touch the part
        q_lo, ep2, er2 = cell.plan_ik(tcp, mat, q0=q_hi, ignore=ignore)              # the pads may touch it here
        if max(ep1, ep2) > 0.002 or max(er1, er2) > 0.03:
            continue
        if not cell.ik.path_free(cell.d.qpos, cell.q_cmd, q_hi, n=20):
            continue
        down = straight(cell, tcp, mat, 0.8, q_goal=q_lo, q_start=q_hi, ignore=set(ignore))
        if down is None:                                                      # the descent itself must be possible
            continue
        cost = np.sum(cell.ik.w * (q_hi - cell.q_cmd) ** 2)
        if best is None or cost < best[0]:
            best = (cost, ang, mat, q_hi, down)
    return None if best is None else (tcp, best[1], best[2], best[3], best[4])


def straight(cell, pos, mat, duration, q_goal=None, q_start=None, ignore=None):
    """Plan a straight-line move; if warm-started IK would flip configuration on the way, guide it towards q_goal."""
    ign = set(cell.part_body.values()) if ignore is None else ignore
    plan = cell.plan_linear(pos, mat, duration, q_start=q_start, ignore=ign)
    if plan is None and q_goal is not None:
        plan = cell.plan_linear(pos, mat, duration, q_start=q_start, ignore=ign, q_goal=q_goal)
    return plan


def vertical(cell, pos, mat, duration, q_goal, ignore=None):
    """Execute a straight up/down move: straight line (guided if needed); if no straight path exists, a slow joint
    move to q_goal, which is the IK solution at the same x-y (so the hand stays close to the vertical)."""
    plan = straight(cell, pos, mat, duration, q_goal=q_goal, ignore=ignore)
    if plan is not None:
        cell.follow(plan)
    else:
        cell.move_joint(q_goal, 1.5 * duration)


def go_ready(cell, duration=1.2):
    """Joint-space move back to the ready posture (above the work surfaces, fingers along x)."""
    cell.move_joint(cell.q_ready, duration)


def ready_posture(cell):
    """The ready posture: the TCP above the work surfaces, gripper down, found once by collision-aware IK from the
    standing posture with a stiff waist. Episodes start in it (raising the arm from the hanging pose would sweep it
    under the rack, so the robot is assumed to have taken its work posture before the line starts)."""
    w = cell.ik.w.copy(); cell.ik.w[:3] = 25.0
    cell.ik.q_rest = cell.q_stand
    q, ep, er = cell.plan_ik(READY[0], down_pose_matrix(READY[1]), q0=cell.q_stand)
    cell.ik.w[:] = w
    if ep > 0.002:
        raise RuntimeError(f"no collision-free ready posture ({ep * 1000:.1f} mm)")
    return q


def start_episode(cell):
    if cell.q_ready is None:
        cell.q_ready = ready_posture(cell)
    cell.reset()
    cell.wait(0.3)
    return True


def pick_and_place(cell, name, rng, pose_noise=None, slot=None, estimator=None):
    """One part from the belt to its compartment. Returns a result dict. With `estimator` (perception/estimator.py)
    the robot knows only what the camera tells it: the class picks the compartment and the gripper settings, the
    centre and heading pick the grasp. The outcome is always judged against the part's true compartment."""
    res = dict(part=name, result=None, place_err_mm=None, grip_width_mm=None, t_start=round(cell.t, 2))
    col, row = P.RACK_SLOT[name] if slot is None else slot
    sx_true, sy_true = P.rack_slot_xy(col, row)
    sx, sy = sx_true, sy_true
    g = GEOM[name]

    spawn_on_belt(cell, name, rng)
    cell.phase = "conveyor: part runs to the light barrier"
    if not cell.run_belt_until_barrier():
        res["result"] = "belt_timeout"; return res
    cell.wait(0.4)                                                          # let the part settle on the stopped belt
    cell.on_belt.discard(name)
    t_pick = cell.t

    est = None
    if estimator is not None:
        cell.phase = "perception: head camera"
        cell.wait(PERCEPTION_S)                                             # exposure, transfer, inference
        rng_e = getattr(estimator, "rng", rng)                                # own noise stream if it has one
        est = estimator.estimate(cell, rng_e, name)
        if est is None:
            res["result"] = "not_detected"; return res
        res["seen_as"] = est["name"]
        p_true, _ = cell.part_pose(name)
        res["est_err_mm"] = res["head_err_mm"] = round(float(np.hypot(*(np.asarray(est["pos"][:2]) - p_true[:2]))) * 1000, 1)
        g = GEOM[est["name"]]                                               # the robot's belief from here on
        if slot is None:
            sx, sy = P.rack_slot_xy(*P.RACK_SLOT[est["name"]])
    cell.phase = "plan grasp: collision-checked IK"
    plan = choose_grasp(cell, name, pose_noise, rng, est)
    if plan is None:
        res["result"] = "ik_fail_pick"; return res
    tcp, ang, mat, q_hover, descent = plan
    cell.phase = "approach"
    cell.set_gripper(min(g["width"] + 0.03, MAX_OPEN), 0.0)
    cell.move_joint(q_hover, 1.0)                                           # empty hand: joint space at hover height
    refiner = getattr(estimator, "refiner", None)
    if est is not None and refiner is not None:                             # second look, wrist camera, ~12 cm
        cell.wait(SETTLE)
        cell.phase = "perception: wrist camera"
        cell.wait(PERCEPTION_S)
        est2 = refiner.refine(cell, rng_e, est)
        plan2 = None if est2 is None else choose_grasp(cell, name, None, rng, est2)
        if plan2 is not None:
            est, plan = est2, plan2
            tcp, ang, mat, q_hover, descent = plan
            p_true, _ = cell.part_pose(name)
            res["est_err_mm"] = round(float(np.hypot(*(np.asarray(est["pos"][:2]) - p_true[:2]))) * 1000, 1)
            cell.phase = "approach"
            cell.move_joint(q_hover, 0.5)
    cell.follow(descent)                                                    # approach and retreat in straight lines
    cell.wait(SETTLE)
    cell.phase = "grasp: 40 N per jaw, force-limited"
    cell.set_gripper(0.0, 0.5)                                              # close: the servos squeeze at the force limit
    width = cell.finger_opening()
    p0_part, _ = cell.part_pose(name)
    res["grip_width_mm"] = round(width * 1000, 1)
    if width < 0.5 * g["width"] or cell.pads_touching(name) < 2:
        res["result"] = "grasp_miss"
        cell.set_gripper(MAX_OPEN, 0.3); vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.6, q_hover); go_ready(cell)
        return res
    cell.phase = "lift"
    vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.7, q_hover)                # lift

    # where the part sits in the hand now (it may have shifted while lifting)
    p_tcp, m_tcp = cell.tcp(); p_part, _ = cell.part_pose(name)
    held = (p_part[2] > P.SURFACE_Z + 0.03 and abs((p_tcp[2] - p_part[2]) - (tcp[2] - p0_part[2])) < 0.02
            and cell.finger_opening() > 0.5 * g["width"])                    # rose with the hand, fingers not shut
    if not held:
        res["result"] = "dropped"; go_ready(cell); return res
    if est is None:
        off = m_tcp.T @ (p_part - p_tcp)                                    # part centre in the gripper frame
    else:                                                                   # from the estimate: the fingers centre
        off = mat.T @ (np.asarray(est["pos"], float) - tcp)                 # the part across the jaws (gripper y)
        off[1] = 0.0
    # finger angle over the slot: long parts must lie along a compartment axis. With the part in the hand the
    # transfer is a straight line at hover height (no joint-space swing), planned in full before it starts.
    if g["axis"] == "any":
        cands = [wrap_half_pi(ang) + k * np.pi / 6 for k in range(-3, 3)]
    else:
        cands = [0.0, np.pi / 2, -np.pi / 2, np.pi]
    cands = sorted(cands, key=lambda a: abs(wrap_half_pi(a - ang)))
    target_part = np.array([sx, sy, P.SURFACE_Z + g["half_h"] + 0.004])
    ign = {cell.part_body[name]}
    plan_t = plan_d = None
    for a in cands:
        pm = down_pose_matrix(a)
        ptcp = target_part - pm @ off
        ptcp[2] = max(ptcp[2], MIN_TCP_Z)
        hover = [ptcp[0], ptcp[1], HOVER_Z]
        plan_t = cell.plan_linear(hover, pm, TRANSFER_S, ignore=ign)
        if plan_t is None:                                                  # two straight legs via the ready point
            leg1 = cell.plan_linear(READY[0], down_pose_matrix(READY[1]), TRANSFER_S * 0.6, ignore=ign)
            leg2 = leg1 and cell.plan_linear(hover, pm, TRANSFER_S * 0.6, q_start=leg1[-1], ignore=ign)
            plan_t = leg1 + leg2 if leg2 else None
        if plan_t is None:
            continue
        q_low, ep, _ = cell.plan_ik(ptcp, pm, q0=plan_t[-1], ignore=ign)
        plan_d = straight(cell, ptcp, pm, 0.8, q_goal=q_low if ep < 0.002 else None, q_start=plan_t[-1], ignore=ign)
        if plan_d is not None:
            break
    if plan_d is None:
        res["result"] = "ik_fail_place"; cell.set_gripper(MAX_OPEN, 0.3); go_ready(cell); return res
    cell.phase = "transfer: straight line to the rack"
    cell.follow(plan_t)
    cell.phase = "place"
    cell.follow(plan_d)
    cell.wait(SETTLE)
    cell.phase = "release and return"
    cell.set_gripper(min(g["width"] + 0.02, MAX_OPEN), 0.35)
    vertical(cell, [ptcp[0], ptcp[1], HOVER_Z], pm, 0.6, plan_t[-1])           # retreat
    go_ready(cell, 1.0)
    cell.wait(0.3)

    # outcome: the part's centre inside the right compartment, resting on its floor
    p_part, _ = cell.part_pose(name)
    v = cell.d.qvel[cell.part_vadr[name]:cell.part_vadr[name] + 3]
    inner = P.RACK["cell"] / 2000
    res["place_err_mm"] = round(float(np.hypot(p_part[0] - sx_true, p_part[1] - sy_true)) * 1000, 1)
    res["cycle_s"] = round(cell.t - t_pick, 2)
    if np.linalg.norm(v) > 0.02:
        res["result"] = "not_settled"
    elif abs(p_part[0] - sx_true) < inner and abs(p_part[1] - sy_true) < inner and p_part[2] < P.SURFACE_Z + 0.05:
        res["result"] = "placed"
    elif p_part[2] < P.SURFACE_Z - 0.1:
        res["result"] = "dropped"
    else:
        res["result"] = "wrong_slot"
    return res


def clear_part(cell, name):
    """After a failed attempt the part is taken off the line (an operator or a reject flap would do this), so the next
    part does not find the light barrier already blocked."""
    from sim.scene import PARK
    cell.on_belt.discard(name)
    cell.place_part(name, PARK[name], 0.0)


def run_episode(cell, rng, pose_noise=None, order=None, estimator=None):
    """Reset, then every component once in a random order. Returns the list of per-part results."""
    start_episode(cell)
    order = list(order) if order is not None else list(rng.permutation(P.COMPONENTS))
    results = []
    for n in order:
        r = pick_and_place(cell, n, rng, pose_noise, estimator=estimator)
        if r["result"] not in ("placed", "wrong_slot"):
            clear_part(cell, n)
        r["part"] = str(r["part"])
        results.append(r)
    return results
