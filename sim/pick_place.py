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
BIN_XY = P.BIN["centre"]            # defective parts are dropped into the reject bin from hover height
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


def wrist_cam_offset(cell):
    """Wrist camera position relative to the TCP, in the gripper (TCP site) frame; fixed by the CAD."""
    if getattr(cell, "_cam_off", None) is None:
        m, d = cell.m, cell.d
        p_t, m_t = cell.tcp()
        cell._cam_off = m_t.T @ (d.cam_xpos[m.camera("wrist_cam").id] - p_t)
    return cell._cam_off


def look_pose(cell, xy, mat, q0):
    """Joint posture that puts the wrist camera (not the fingers) straight above xy at hover height, with the same
    finger angle as the grasp: the whole part is then in view. None if it does not solve or the move is not free."""
    off = mat @ wrist_cam_offset(cell)
    pos = [xy[0] - off[0], xy[1] - off[1], HOVER_Z]
    q, ep, er = cell.plan_ik(pos, mat, q0=q0)
    if ep > 0.002 or er > 0.03 or not cell.ik.path_free(cell.d.qpos, cell.q_cmd, q, n=20):
        return None
    return q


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
    bin_target = False
    defects = getattr(cell, "defects", None)
    res["defect"] = defects.state[name] if defects is not None else "ok"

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
    faults = getattr(cell, "faults", None)                                 # phase 7: injected faults
    retries = getattr(cell, "retries", 0)                                   # phase 7: recovery (0 = off)
    refiner = getattr(estimator, "refiner", None)
    inspector = getattr(estimator, "inspector", None)
    first_name = est["name"] if est is not None else name
    res["attempts"] = 0; res["recovered_from"] = []
    failure = None
    for attempt in range(1 + retries):
        res["attempts"] = attempt + 1
        if attempt > 0:                                                     # recovery: hand up and open, at ready
            res["recovered_from"].append(failure)
            cell.phase = f"recovery after {failure}: look again (attempt {attempt + 1})"
            if est is not None:
                cell.wait(PERCEPTION_S)
                est = estimator.estimate(cell, rng_e, name)
                if est is None:
                    failure = "lost"; break
                est = dict(est, name=first_name)                            # keep the first identification
        failure = None
        cell.phase = "plan grasp: collision-checked IK"
        plan = choose_grasp(cell, name, pose_noise, rng, est)
        if plan is None:
            failure = "ik_fail_pick"; continue
        tcp, ang, mat, q_hover, descent = plan
        cell.phase = "approach"
        cell.set_gripper(min(g["width"] + 0.03, MAX_OPEN), 0.0)
        q_look = None
        if est is not None and refiner is not None:                         # second look: wrist camera over the part
            q_look = look_pose(cell, est["pos"][:2], mat, q_hover)
        cell.move_joint(q_hover if q_look is None else q_look, 1.0)         # empty hand: joint space at hover height
        if est is not None and refiner is not None:                         # wrist camera, ~14 cm above the part
            cell.wait(SETTLE)
            inspecting = inspector is not None and attempt == 0
            cell.phase = "perception: wrist camera" + (" (inspection)" if inspecting else "")
            cell.wait(PERCEPTION_S)
            est2 = refiner.refine(cell, rng_e, est)
            if inspecting:
                verdict = inspector.inspect(cell, rng_e, est2 or est, refiner.last)
                res["inspect"] = verdict["label"]; res["p_defect"] = round(verdict["p_defect"], 3)
                if verdict["defective"]:
                    sx, sy = BIN_XY; bin_target = True
            plan2 = None if est2 is None else choose_grasp(cell, name, None, rng, est2)
            if plan2 is not None:
                est, plan = est2, plan2
                tcp, ang, mat, q_hover, descent = plan
                p_true, _ = cell.part_pose(name)
                res["est_err_mm"] = round(float(np.hypot(*(np.asarray(est["pos"][:2]) - p_true[:2]))) * 1000, 1)
            if plan2 is not None or q_look is not None:
                cell.phase = "approach"
                cell.move_joint(q_hover, 0.5)
        policy = getattr(cell, "grasp_policy", None)                        # phase 6: learned grasp (SAC)
        if policy is not None and est is not None:
            cell.phase = "grasp: learned policy (SAC), wrist camera, 10 Hz"
            closed, tcp, ang, n_steps = policy.run(cell, name, tcp, ang)
            res["policy_steps"] = n_steps
            mat = down_pose_matrix(ang)
            if not closed:
                failure = "policy_timeout"
                cell.set_gripper(MAX_OPEN, 0.3); vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.6, q_hover)
                go_ready(cell)
                continue
            est = dict(est, pos=np.array([tcp[0], tcp[1], est["pos"][2]]))   # the fingers centre the part
        else:
            cell.follow(descent)                                            # approach and retreat in straight lines
        cell.wait(SETTLE)
        if faults is not None:
            faults.before_close(name)
        cell.phase = "grasp: 40 N per jaw, force-limited"
        cell.set_gripper(0.0, 0.5)                                          # close: the servos squeeze at the force limit
        width = cell.finger_opening()
        p0_part, _ = cell.part_pose(name)
        res["grip_width_mm"] = round(width * 1000, 1)
        if width < 0.5 * g["width"] or cell.pads_touching(name) < 2:
            failure = "grasp_miss"
            cell.set_gripper(MAX_OPEN, 0.3); vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.6, q_hover); go_ready(cell)
            continue
        cell.phase = "lift"
        slipping = faults is not None and faults.start_lift()
        vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.7, q_hover)            # lift
        if slipping:
            faults.end_lift()
        # where the part sits in the hand now (it may have shifted while lifting)
        p_tcp, m_tcp = cell.tcp(); p_part, _ = cell.part_pose(name)
        held = (p_part[2] > P.SURFACE_Z + 0.03 and abs((p_tcp[2] - p_part[2]) - (tcp[2] - p0_part[2])) < 0.02
                and cell.finger_opening() > 0.5 * g["width"])                # rose with the hand, fingers not shut
        if not held:
            failure = "dropped"
            cell.set_gripper(MAX_OPEN, 0.3); go_ready(cell); cell.wait(0.3)
            continue
        break
    if failure is not None:
        res["result"] = failure; return res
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
    if bin_target:                                                          # any finger angle over the bin
        cands = [wrap_half_pi(ang) + k * np.pi / 6 for k in range(-3, 3)]
        cands = sorted(cands, key=lambda a: abs(wrap_half_pi(a - ang)))
    for a in cands:
        pm = down_pose_matrix(a)
        ptcp = target_part - pm @ off
        ptcp[2] = max(ptcp[2], MIN_TCP_Z)
        hover = [ptcp[0], ptcp[1], HOVER_Z]
        if bin_target:                                                      # no descent: release above the bin
            plan_t = cell.plan_linear(hover, pm, TRANSFER_S, ignore=ign)
            if plan_t is None:
                leg1 = cell.plan_linear(READY[0], down_pose_matrix(READY[1]), TRANSFER_S * 0.6, ignore=ign)
                leg2 = leg1 and cell.plan_linear(hover, pm, TRANSFER_S * 0.6, q_start=leg1[-1], ignore=ign)
                plan_t = leg1 + leg2 if leg2 else None
            if plan_t is not None:
                plan_d = []
                break
            continue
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
    if bin_target:
        cell.phase = "transfer: defective part to the reject bin"
        cell.follow(plan_t)
        cell.wait(SETTLE)
        cell.phase = "release into the bin"
        cell.set_gripper(min(g["width"] + 0.02, MAX_OPEN), 0.35)
        cell.wait(0.3)
        go_ready(cell, 1.0)
        cell.wait(0.3)
        return judge_bin(cell, name, res, t_pick)
    cell.phase = "transfer: straight line to the rack"
    cell.follow(plan_t)
    cell.phase = "place"
    cell.follow(plan_d)
    cell.wait(SETTLE)
    cell.phase = "release and return"
    cell.set_gripper(min(g["width"] + 0.02, MAX_OPEN), 0.35)
    if faults is not None:
        faults.at_release(name)
    vertical(cell, [ptcp[0], ptcp[1], HOVER_Z], pm, 0.6, plan_t[-1])           # retreat
    if retries and refiner is not None:                                     # phase 7: is it in its compartment?
        cell.wait(SETTLE)
        cell.phase = "check: wrist camera into the compartment"
        cell.wait(PERCEPTION_S)
        res["slot_check"] = "ok" if slot_occupied(cell, refiner.cam, rng_e, sx, sy, g, first_name) else "flagged"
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


FOOTPRINT_MM2 = {"gear": 1160.0, "bearing": 1420.0, "shaft": 1440.0, "bolt": 620.0, "housing": 1925.0}   # top view, CAD


def slot_occupied(cell, cam, rng, sx, sy, g, name):
    """Wrist-camera check after placing: is there a part's worth of surface inside the compartment (walls excluded,
    3 mm margin) between 3 mm and 60 mm above its floor? Compared with the part's top-view area from the CAD."""
    rgb, depth = cam.capture(cell.d, rng)
    pts = cam.points(cell.d, depth)
    h = pts[..., 2] - P.SURFACE_Z
    inner = P.RACK["cell"] / 2000 - 0.003
    mask = (np.abs(pts[..., 0] - sx) < inner) & (np.abs(pts[..., 1] - sy) < inner) & (h > 0.003) & (h < 0.06)
    area = float(np.sum((depth[mask] / cam.fx) ** 2)) * 1e6                 # mm^2 seen
    return area > 0.5 * FOOTPRINT_MM2[name]


def judge_bin(cell, name, res, t_pick):
    """A part dropped into the reject bin: inside its walls, below the rim."""
    p_part, _ = cell.part_pose(name)
    bx, by = BIN_XY; ix, iy = (P.BIN["size"][0] / 2 - P.BIN["wall"]) / 1000, (P.BIN["size"][1] / 2 - P.BIN["wall"]) / 1000
    res["cycle_s"] = round(cell.t - t_pick, 2)
    inside = abs(p_part[0] - bx) < ix and abs(p_part[1] - by) < iy and p_part[2] < P.BIN["rim_z"]
    res["result"] = "rejected" if inside else "dropped"
    return res


def clear_part(cell, name):
    """After a failed attempt the part is taken off the line (an operator or a reject flap would do this), so the next
    part does not find the light barrier already blocked."""
    from sim.scene import PARK
    cell.on_belt.discard(name)
    cell.place_part(name, PARK[name], 0.0)


def run_episode(cell, rng, pose_noise=None, order=None, estimator=None, defect_rng=None, defect_rate=0.0):
    """Reset, then every component once in a random order. Returns the list of per-part results. With `defect_rng`,
    each part is defective with probability `defect_rate` (sim/defects.py), drawn from its own random stream so the
    rest of the episode (order, belt positions) stays the same as without defects."""
    from sim.defects import draw
    start_episode(cell)
    order = list(order) if order is not None else list(rng.permutation(P.COMPONENTS))
    results = []
    for n in order:
        if defect_rng is not None:
            cell.defects.apply(n, draw(defect_rng, n, defect_rate), defect_rng)
        r = pick_and_place(cell, n, rng, pose_noise, estimator=estimator)
        if r["result"] not in ("placed", "wrong_slot"):
            clear_part(cell, n)
        r["part"] = str(r["part"])
        results.append(r)
    return results
