"""Conventional pick-and-place (milestone 1): conveyor -> storage rack, one compartment per part type.

The part's pose comes from the simulator (ground truth; the vision phase replaces it with the camera estimate), and the
optional `pose_noise` adds a perception-like error. Per part:

  spawn on the belt -> belt runs until the light barrier -> grasp planning (finger angle, height, IK check)
  -> above -> down -> close -> grip check -> lift -> over the slot -> down -> open -> up -> ready

The result of every attempt is one of: placed (in the right compartment), wrong_slot, dropped, grasp_miss,
belt_timeout, not_settled, ik_fail_pick, ik_fail_place; with recovery (phase 7) also lost (no longer on the belt),
not_found (the wrist camera does not see it), upright (still on its edge after a push) and at_guide (a shaft that
could not be rolled away from a side guide).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from cad import params as P
from sim.ik import down_pose_matrix
from perception.estimator import END_STOP_Y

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
GRIP_FORCE_MIN = 10.0               # N on each pad to count as holding (the drive clamps with 40 N per jaw)
CLOSED_FRAC = 0.25                  # finger opening below this share of the part width: closed on nothing. Not
                                    # higher: soft pads sink in by up to ~2.6 mm per side (physics bench, the bolt)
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
    clear = [a for a in cands if grasp_opening(cell, g, tcp, a) is not None]
    best = best_pose(cell, tcp, clear, ignore={cell.part_body[name]})
    if best is None and g["axis"] == "any":
        from perception.estimator import rack_compartment
        if rack_compartment(tcp[:2]) is not None:                           # in the rack (re-pick): 5 deg steps,
            fine = [a for a in np.radians(np.arange(-90, 90, 5)) if grasp_opening(cell, g, tcp, a) is not None]
            ign = {cell.part_body[name]}                                    # e.g. the diagonal of a corner
            return best_pose(cell, tcp, fine, ignore=ign) or best_pose(cell, tcp, [a + np.pi for a in fine], ignore=ign)
    if best is None and len(clear) < len(cands):                            # next to a guide: try the hand turned round
        best = best_pose(cell, tcp, [a + np.pi for a in clear], ignore={cell.part_body[name]})
    return best


def grasp_opening(cell, g, tcp, ang):
    """How far to open the fingers for this grasp: normally the part width + 30 mm; next to a side guide or the end
    stop as little as + 12 mm (the wrist camera places the part to about 1 mm), if that lets the fingers in. None if
    even that does not fit."""
    for extra in (0.03, 0.02, 0.012):
        opening = min(g["width"] + extra, MAX_OPEN)
        if fingers_clear(cell, tcp, ang, opening):
            return opening
    return None


BELT_CHANNEL = P.CONV["belt_width"] / 2000 + 0.005     # m from the belt centre line to the inner face of a side guide


def fingers_clear(cell, tcp, ang, opening):
    """Can the open fingers come down at finger angle `ang` and close without a side guide or the end stop in their
    way? The fingers and the space they sweep while closing must lie inside the channel the guides and the end stop
    form (workstation layout from the CAD). Only parts that ended up next to a guide (after a drop) are affected."""
    if tcp[2] - PAD_HALF > P.SURFACE_Z + P.CONV["side_guide_h"] / 1000:      # fingers end above the guides
        return True
    from perception.estimator import rack_compartment
    box = rack_compartment(tcp[:2])
    if box is not None:                                                     # a re-pick from the rack: inside the walls
        u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]])
        reach = opening / 2 + P.GRIPPER["finger_t"] / 1000; half_w = P.GRIPPER["finger_w"] / 2000
        inner = P.RACK["cell"] / 2000 - 0.001
        return all(np.all(np.abs(np.asarray(tcp[:2]) + su * reach * u + sv * half_w * v - box[1]) < inner)
                   for su in (-1, 1) for sv in (-1, 1))
    u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]])
    reach = opening / 2 + P.GRIPPER["finger_t"] / 1000; half_w = P.GRIPPER["finger_w"] / 2000
    for su in (-1, 1):
        for sv in (-1, 1):
            c = np.asarray(tcp[:2]) + su * reach * u + sv * half_w * v
            if abs(c[0] - P.CONV["centre_x"]) > BELT_CHANNEL - 0.001 or c[1] < END_STOP_Y + 0.001:
                return False
    return True


def wrist_cam_offset(cell):
    """Wrist camera position relative to the TCP, in the gripper (TCP site) frame; fixed by the CAD."""
    if getattr(cell, "_cam_off", None) is None:
        m, d = cell.m, cell.d
        p_t, m_t = cell.tcp()
        cell._cam_off = m_t.T @ (d.cam_xpos[m.camera("wrist_cam").id] - p_t)
    return cell._cam_off


def look_pose(cell, xy, mat, q0, z=HOVER_Z):
    """Joint posture that puts the wrist camera (not the fingers) straight above xy with the TCP at height z (hover
    height by default), with the same finger angle as the grasp: the whole part is then in view. None if it does not
    solve or the move is not free."""
    off = mat @ wrist_cam_offset(cell)
    pos = [xy[0] - off[0], xy[1] - off[1], z]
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


def search_at_rest(cell, estimator, rng, known, timeout=3.0):
    """Search the belt until the part has come to rest: a dropped part, a shaft above all, can still be rolling. Two
    head-camera frames 0.25 s apart must agree to 2 mm. None if the part is not on the belt."""
    found = estimator.search(cell, rng, known)
    t_end = cell.t + timeout
    while found is not None and cell.t < t_end:
        cell.wait(0.25)
        again = estimator.search(cell, rng, known)
        if again is None:
            return None
        moved = np.hypot(*(again["pos"][:2] - found["pos"][:2]))
        found = again
        if moved < 0.002:
            break
    return found


def relocate(cell, estimator, rng, name, known):
    """Recovery: find the part again after a miss or a drop. A dropped part can bounce far from the stop zone, so the
    head camera searches the whole belt (depth only; the class is already known). If the part lies upstream of the
    light barrier, the belt brings it back, as it brought it the first time. None if it is no longer on the belt."""
    cell.phase = "recovery: head camera, whole belt"
    cell.wait(PERCEPTION_S)
    if not hasattr(estimator, "search"):
        return estimator.estimate(cell, rng, name)
    found = search_at_rest(cell, estimator, rng, known)
    if found is not None and found["pos"][1] < END_STOP_Y + 0.055:          # at the end stop: no room for a finger
        cell.phase = "recovery: belt runs back, away from the end stop"
        cell.on_belt.add(name)                                              # (simulation bookkeeping: what the belt carries)
        cell.run_belt_back(END_STOP_Y + 0.075 - found["pos"][1])
        cell.wait(0.3)
        cell.on_belt.discard(name)
        found = search_at_rest(cell, estimator, rng, known)
    if found is not None and found["pos"][1] > cell.barrier_y and not cell.barrier_broken():
        cell.phase = "recovery: belt brings the part back to the light barrier"
        cell.on_belt.add(name)                                              # (simulation bookkeeping: what the belt carries)
        ok = cell.run_belt_until_barrier()
        cell.wait(0.4)
        cell.on_belt.discard(name)
        if not ok:
            return None
        cell.wait(PERCEPTION_S)
        found = estimator.search(cell, rng, known)
    return found


ROLL_PRESS, ROLL_STROKE = 0.0035, 0.020    # m: finger ends into the top of the shaft (the arm sags ~2 mm), stroke


def roll_away(cell, refiner, rng, est, res):
    """Recovery for a shaft lying along a side guide, too close to it for a finger to get in between: look with the
    wrist camera, then set the edge of one finger (8 mm, clear of the guide) on top of the shaft and move it 20 mm
    towards the belt centre; the shaft rolls and slides 8-19 mm away from the guide (Sim, tested at both guides).
    False if it is not at a guide, does not lie along it, or the arm cannot make the move."""
    if refiner is None or abs(est["pos"][0] - P.CONV["centre_x"]) < BELT_CHANNEL - 0.04:
        return False                                                        # not at a guide
    q_look = look_pose(cell, est["pos"][:2], down_pose_matrix(0.0), cell.q_cmd)
    if q_look is None:
        return False
    cell.phase = "recovery: shaft at the side guide, wrist camera"
    cell.move_joint(q_look, 1.0)
    cell.wait(SETTLE + PERCEPTION_S)
    est = refiner.refine(cell, rng, est)
    if est is None:
        return False
    c = np.asarray(est["pos"][:2], float)
    n = np.array([-np.sin(est["yaw"]), np.cos(est["yaw"])])                 # across the shaft
    n *= -np.sign(n[0] * (c[0] - P.CONV["centre_x"])) or 1.0                # towards the belt centre
    if abs(n[0]) < 0.5:
        return False                                                        # end-on to the guide: grasp it instead
    t = P.GRIPPER["finger_t"] / 1000; gap = 0.03                            # finger thickness, opening for the roll
    f = c - n * (t / 2 - 0.0015)                                            # the guide-side finger: its front edge
    tcp0 = f + n * (gap / 2 + t / 2)                                        # just past the top of the shaft
    tcp1 = tcp0 + n * ROLL_STROKE
    z = P.SURFACE_Z + P.SHAFT["d"] / 1000 - ROLL_PRESS + PAD_HALF
    ign = set(cell.part_body.values())
    cell.set_gripper(gap, 0.3)                                              # plan with the fingers as they will be
    for turn in (0.0, np.pi):
        mat = down_pose_matrix(np.arctan2(n[1], n[0]) + turn)             # fingers one behind the other along n
        q_hi, ep, er = cell.plan_ik([tcp0[0], tcp0[1], HOVER_Z], mat)
        if ep > 0.002 or er > 0.03 or not cell.ik.path_free(cell.d.qpos, cell.q_cmd, q_hi, n=20):
            continue
        down = straight(cell, [tcp0[0], tcp0[1], z], mat, 0.6, q_start=q_hi, ignore=ign)
        roll = down and straight(cell, [tcp1[0], tcp1[1], z], mat, 0.5, q_start=down[-1], ignore=ign)
        if roll:
            break
    else:
        return False
    cell.phase = "recovery: roll the shaft away from the side guide"
    cell.move_joint(q_hi, 0.8)
    cell.follow(down); cell.follow(roll)
    vertical(cell, [tcp1[0], tcp1[1], HOVER_Z], mat, 0.5, q_hi)
    cell.set_gripper(MAX_OPEN, 0.3)
    res["rolled"] = res.get("rolled", 0) + 1
    return True


def look_and_tip(cell, refiner, rng, est, res):
    """Recovery when no grasp fits (e.g. a part standing on its edge right at a side guide): look with the wrist camera
    anyway, and if the part is not lying flat, push it over. True if it was pushed."""
    for ang in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
        q_look = look_pose(cell, est["pos"][:2], down_pose_matrix(ang), cell.q_cmd)
        if q_look is not None:
            break
    else:
        return False
    cell.phase = "recovery: no grasp fits, look with the wrist camera"
    cell.move_joint(q_look, 1.0)
    cell.wait(SETTLE + PERCEPTION_S)
    est2 = refiner.refine(cell, rng, est)
    if est2 is None or not est2.get("upright"):
        return False
    cell.phase = "recovery: the part stands on its edge, push it over"
    ok = tip_over(cell, est2, q_look)
    res["tipped" if ok else "tip_fail"] = res.get("tipped" if ok else "tip_fail", 0) + 1
    return ok


def tip_over(cell, est, q_ref):
    """Push a round part that stands on its edge (or leans) over, so that it lies flat: fingers closed, the hand comes
    down beside it, clear of it, then moves straight through where its top is, at 2/3 of its height (above the side
    guide if the push starts over it). Returns False if the arm cannot do the move (nothing is touched then)."""
    d0 = np.asarray(est["push_dir"], float); ridge = np.asarray(est["ridge"], float)
    reach = P.GRIPPER["finger_w"] / 2000                                    # finger half-width along the push
    ign = set(cell.part_body.values())
    plan = None
    for d, back in ((d0, est["back"]), (-d0, est.get("front"))):           # the other way only if clear of guides
        if back is None:
            continue
        start = ridge + d * (back - reach - 0.008)
        end = ridge + d * 0.03
        over_guide = abs(start[0] - P.CONV["centre_x"]) > BELT_CHANNEL - 0.012
        if over_guide and d is not d0:
            continue
        tip = P.SURFACE_Z + 0.65 * est["top_h"]
        if over_guide:                                                      # starts over the guide: stay above it
            tip = max(tip, P.SURFACE_Z + P.CONV["side_guide_h"] / 1000 + 0.004)
        z = tip + PAD_HALF                                                  # TCP height for the fingertips at `tip`
        for turn in (0.0, np.pi):
            mat = down_pose_matrix(np.arctan2(d[1], d[0]) + np.pi / 2 + turn)   # fingers side by side across the push
            q_hi, ep, er = cell.plan_ik([start[0], start[1], HOVER_Z], mat, q0=q_ref)
            if ep > 0.002 or er > 0.03 or not cell.ik.path_free(cell.d.qpos, cell.q_cmd, q_hi, n=20):
                continue
            down = straight(cell, [start[0], start[1], z], mat, 0.6, q_start=q_hi)   # must not touch the part
            push = down and straight(cell, [end[0], end[1], z], mat, 0.8, q_start=down[-1], ignore=ign)
            if push:
                plan = (q_hi, down, push, end, mat); break
        if plan:
            break
    if plan is None:
        return False
    q_hi, down, push, end, mat = plan
    cell.set_gripper(0.0, 0.3)
    cell.move_joint(q_hi, 0.8)
    cell.follow(down); cell.follow(push)
    cell.wait(0.3)
    vertical(cell, [end[0], end[1], HOVER_Z], mat, 0.5, q_hi)
    cell.set_gripper(MAX_OPEN, 0.3)
    return True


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
    cell.rack_filled = {}                                                   # compartments the robot has filled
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
                est = relocate(cell, estimator, rng_e, name, first_name)
                if est is None:
                    failure = "lost"; break
                est = dict(est, name=first_name)                            # keep the first identification
        failure = None
        cell.phase = "plan grasp: collision-checked IK"
        if attempt > 0:                                                     # plan with the fingers as narrow as they
            cell.set_gripper(min(g["width"] + 0.012, MAX_OPEN), 0.3)        # may open (grasp_opening)
        plan = choose_grasp(cell, name, pose_noise, rng, est)
        lost = False
        for _ in range(3 if attempt > 0 and est is not None and est["name"] == "shaft" else 0):
            if plan is not None or not roll_away(cell, refiner, rng_e, est, res):   # shaft at a guide: roll it away
                break
            go_ready(cell)
            est = relocate(cell, estimator, rng_e, name, first_name)
            if est is None:
                lost = True; break
            est = dict(est, name=first_name)
            plan = choose_grasp(cell, name, pose_noise, rng, est)
        if lost:                                                            # (est is None also means: poses from
            failure = "lost"; break                                         # the simulator, no camera)
        if plan is None:
            if res.get("rolled"):
                failure = "at_guide"; continue
            if attempt > 0 and refiner is not None and look_and_tip(cell, refiner, rng_e, est, res):
                failure = "upright"; go_ready(cell); continue               # pushed over: next attempt looks again
            failure = "ik_fail_pick"; continue
        tcp, ang, mat, q_hover, descent = plan
        cell.phase = "approach"
        cell.set_gripper(grasp_opening(cell, g, tcp, ang) or min(g["width"] + 0.03, MAX_OPEN), 0.0)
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
            if est2 is not None and attempt > 0 and est2.get("upright"):  # recovery: on its edge, push it over
                cell.phase = "recovery: the part stands on its edge, push it over"
                ok = tip_over(cell, est2, q_hover)
                res["tipped" if ok else "tip_fail"] = res.get("tipped" if ok else "tip_fail", 0) + 1
                cell.move_joint(q_hover if q_look is None else q_look, 0.8)
                cell.wait(SETTLE)
                cell.phase = "perception: wrist camera"
                cell.wait(PERCEPTION_S)
                est2 = refiner.refine(cell, rng_e, est2)
                if est2 is not None and est2.get("upright"):
                    failure = "upright"; go_ready(cell); continue
            if est2 is None and attempt > 0:                                # recovery: never grasp blind
                failure = "not_found"; go_ready(cell); continue
            if inspecting:
                verdict = inspector.inspect(cell, rng_e, est2 or est, refiner.last)
                res["inspect"] = verdict["label"]; res["p_defect"] = round(verdict["p_defect"], 3)
                if verdict["defective"]:
                    sx, sy = BIN_XY; bin_target = True
            plan2 = None if est2 is None else choose_grasp(cell, name, None, rng, est2)
            if plan2 is not None:
                est, plan = est2, plan2
                tcp, ang, mat, q_hover, descent = plan
                cell.set_gripper(grasp_opening(cell, g, tcp, ang) or min(g["width"] + 0.03, MAX_OPEN), 0.0)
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
        p0_part, _ = cell.part_pose(name)                                   # (evaluation only, see held_truth)
        res["grip_width_mm"] = round(width * 1000, 1)
        if width < CLOSED_FRAC * g["width"] or cell.pad_forces()[0] < GRIP_FORCE_MIN:  # pad force sensors decide
            failure = "grasp_miss"
            cell.set_gripper(MAX_OPEN, 0.3); vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.6, q_hover); go_ready(cell)
            continue
        cell.phase = "lift"
        slipping = faults is not None and faults.start_lift()
        vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.7, q_hover)            # lift
        if slipping:
            faults.end_lift()
        # still holding it? The pad force sensors and the finger opening (the robot's own sensors) decide
        p_tcp, m_tcp = cell.tcp(); p_part, _ = cell.part_pose(name)
        force = cell.pad_forces()[0]; res["pad_force_n"] = round(force, 1)
        held = force >= GRIP_FORCE_MIN and cell.finger_opening() > CLOSED_FRAC * g["width"]
        res.setdefault("held_check", []).append(                            # evaluation only: was the sensor right?
            [bool(held), bool(p_part[2] > P.SURFACE_Z + 0.03 and abs((p_tcp[2] - p_part[2]) - (tcp[2] - p0_part[2])) < 0.02)])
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
        if res["slot_check"] == "flagged":
            res["slot_check"] = recheck_and_repick(cell, refiner, rng_e, name, first_name, g, sx, sy, res)
        if res["slot_check"].startswith("ok"):
            cell.rack_filled[(sx, sy)] = first_name                         # the robot's record of the rack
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


CHECK_TCP_Z = HOVER_Z + 0.14       # TCP height for the second look into the rack: camera ~29 cm above its floor


HIGH_LOOK_H_MIN = 0.006            # m: from ~29 cm the wrist camera's depth noise is ~1.7 mm (1 sigma); every part
                                    # stands at least 10 mm above the floor


def slot_area(pts, depth, cam, sx, sy):
    """Top-view area (mm^2) of whatever lies in compartment (sx, sy), seen from the high look: 6 mm clear of the
    walls (their inner faces are in view), 6-60 mm above the floor, isolated noise pixels removed."""
    from scipy import ndimage
    h = pts[..., 2] - P.SURFACE_Z
    inner = P.RACK["cell"] / 2000 - 0.006
    mask = (np.abs(pts[..., 0] - sx) < inner) & (np.abs(pts[..., 1] - sy) < inner) & (h > HIGH_LOOK_H_MIN) & (h < 0.06)
    mask = ndimage.binary_opening(mask, iterations=1)
    return float(np.sum((depth[mask] / cam.fx) ** 2)) * 1e6


def high_look(cell, refiner, rng, xy, phase):
    """Wrist camera straight above xy from CHECK_TCP_Z (first finger angle that solves): (pts, depth, mat), or None."""
    for ang in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
        mat = down_pose_matrix(ang)
        q = look_pose(cell, xy, mat, cell.q_cmd, z=CHECK_TCP_Z)
        if q is not None:
            break
    else:
        return None
    cell.phase = phase
    cell.move_joint(q, 0.8)
    cell.wait(SETTLE + PERCEPTION_S)
    _, depth = refiner.cam.capture(cell.d, rng)
    return refiner.cam.points(cell.d, depth), depth, mat


REPICK_TRIES = 2


def recheck_and_repick(cell, refiner, rng, name, known, g, sx, sy, res):
    """After a flagged placement: look again from higher up, straight above the compartment (from hover height the
    45 mm walls hide a band ~26 mm wide along each wall; from here ~10 mm). If the part is there after all, the flag
    was a false alarm. If not, find it (another compartment; from above a corner compartment the far column is out
    of view, 58 deg lens, ~0.42 x 0.32 m at this height, so then above each other column in turn, nearest first),
    pick it up again and put it in its own compartment, then check once more; a second try if the re-pick fails.
    Returns the final check: "ok (second look)", "ok (re-picked)" or "flagged" (left for the operator)."""
    look = high_look(cell, refiner, rng, (sx, sy), "check: flagged, second look from higher up")
    if look is None:
        return "flagged"
    pts, depth, _ = look
    if slot_area(pts, depth, refiner.cam, sx, sy) > 0.25 * FOOTPRINT_MM2[known]:
        return "ok (second look)"
    for attempt in range(REPICK_TRIES):
        est = find_on_rack(pts, depth, refiner.cam, known, cell.rack_filled, (sx, sy)) if attempt == 0 else None
        for cx in sorted(rack_columns(), key=lambda c: abs(c - (sx if attempt == 0 else last_x))):
            if est is not None:
                break
            if attempt == 0 and abs(cx - sx) < 1e-3:
                continue                                            # already seen from above its own compartment
            look = high_look(cell, refiner, rng, (cx, P.RACK["centre"][1]), "check: look for the part in the rack")
            if look is not None:
                est = find_on_rack(look[0], look[1], refiner.cam, known, cell.rack_filled, (sx, sy), column=cx)
        if est is None:
            return "flagged"
        last_x = est["pos"][0]
        res["repicked"] = res.get("repicked", 0) + 1
        if repick(cell, refiner, rng, name, known, g, est, sx, sy, res):
            break
    else:
        return "flagged"
    look = high_look(cell, refiner, rng, (sx, sy), "check: wrist camera into the compartment")
    if look is None:
        return "flagged"
    ok = slot_area(look[0], look[1], refiner.cam, sx, sy) > 0.25 * FOOTPRINT_MM2[known]
    return "ok (re-picked)" if ok else "flagged"


def rack_columns():
    """x of the rack's column centres (world)."""
    return [P.rack_slot_xy(i, 0)[0] for i in range(P.RACK["cols"])]


def find_on_rack(pts, depth, cam, known, filled, target, column=None):
    """The misplaced part in a high wrist-camera view of the rack: the largest blob 6-60 mm above the floor inside a
    compartment that is not its own and that the robot has not filled itself (it knows what it put where). With
    `column`, only that rack column is searched (the one the camera is above)."""
    from scipy import ndimage
    from perception.estimator import rack_interior, footprint_pose
    h = pts[..., 2] - P.SURFACE_Z
    mask = rack_interior(pts, margin=0.006) & (h > HIGH_LOOK_H_MIN) & (h < 0.06)
    inner = P.RACK["cell"] / 2000
    for (cx, cy) in list(filled) + [target]:
        mask &= ~((np.abs(pts[..., 0] - cx) < inner) & (np.abs(pts[..., 1] - cy) < inner))
    if column is not None:
        mask &= np.abs(pts[..., 0] - column) < inner
    lab, n = ndimage.label(ndimage.binary_opening(mask, iterations=1))
    if n == 0:
        return None
    area = ndimage.sum((depth / cam.fx) ** 2, lab, range(1, n + 1))
    if area.max() < 0.3 * FOOTPRINT_MM2[known] * 1e-6:
        return None
    blob = lab == (np.argmax(area) + 1)
    centre, yaw = footprint_pose(pts[blob][:, :2], h[blob], known)
    return dict(name=known, pos=np.array([centre[0], centre[1], P.SURFACE_Z + GEOM[known]["half_h"]]), yaw=float(yaw))


SLIDE_HALF = {"gear": None, "bearing": None,                                # top-view half sizes (along, across)
              "housing": (P.HOUSING["size"][0] / 2000, P.HOUSING["size"][1] / 2000),
              "shaft": (P.SHAFT["length"] / 2000, P.SHAFT["d"] / 2000),
              "bolt": ((P.BOLT["length"] + P.BOLT["head_h"]) / 2000, P.BOLT["head_af"] / 2000)}
SLIDE_GAPS = (0.0015, 0.001)        # m between the pushing finger and the part before the push (1 mm if 1.5 is tight)


def half_extent(known, yaw, n):
    """Half the part's top-view extent along unit vector n (round parts: the radius; the housing: its block)."""
    hb = SLIDE_HALF[known]
    if hb is None:
        return GEOM[known]["width"] / 2
    ax = np.array([np.cos(yaw), np.sin(yaw)])
    return hb[0] * abs(ax @ n) + hb[1] * abs(ax[0] * n[1] - ax[1] * n[0])


def slide_from_wall(cell, refiner, rng, est, known, res):
    """A part pushed into a rack corner, too close to the walls for the fingers to get round it: with the fingers
    wide open and lined up with the push, set one finger down in the gap between the part and a wall (the other lands
    clear of the part on the far side) and push the part towards the compartment centre. Push directions tried: to
    the centre, then along each axis. True if a push was made."""
    from perception.estimator import rack_compartment
    if known not in SLIDE_HALF:
        return False
    c = np.asarray(est["pos"][:2], float)
    box = rack_compartment(c)
    if box is None:
        return False
    to_c = box[1] - c
    dirs = [to_c / (np.linalg.norm(to_c) + 1e-9)] + [np.array(v, float) for v in
                                                      ((np.sign(to_c[0]) or 1.0, 0), (0, np.sign(to_c[1]) or 1.0))]
    if SLIDE_HALF[known] is not None:                                       # a block: first across its narrow side
        across = np.array([-np.sin(est["yaw"]), np.cos(est["yaw"])])
        dirs.insert(0, across * (np.sign(across @ to_c) or 1.0))
    opening = MAX_OPEN; t = P.GRIPPER["finger_t"] / 1000
    z = MIN_TCP_Z + 0.001                                                    # finger tips ~3 mm above the floor
    ign = set(cell.part_body.values())
    cell.set_gripper(opening, 0.3)
    shifts = (0.0, 0.005, -0.005, 0.01, -0.01) if SLIDE_HALF[known] is not None else (0.0,)
    for n, gap, shift in ((n, gap, sh) for n in dirs for gap in SLIDE_GAPS for sh in shifts):
        e_back, e_front = half_extent(known, est["yaw"], -n), half_extent(known, est["yaw"], n)
        if e_back + e_front + 2 * gap > opening:
            continue                                                         # the far finger would land on the part
        stroke = float(to_c @ n) + gap
        tcp0 = c - n * (e_back + gap) + n * opening / 2                    # back finger's inner face just behind it
        tcp0 = tcp0 + shift * np.array([-n[1], n[0]])                      # off-centre along a flat face (corners)
        ang = np.arctan2(n[1], n[0])
        while stroke > 0.006 and not fingers_clear(cell, np.r_[tcp0 + n * stroke, z], ang, opening):
            stroke -= 0.002
        if stroke <= 0.006 or not fingers_clear(cell, np.r_[tcp0, z], ang, opening):
            continue
        tcp1 = tcp0 + n * stroke
        for turn in (0.0, np.pi):
            mat = down_pose_matrix(ang + turn)
            q_hi, ep, er = cell.plan_ik([tcp0[0], tcp0[1], HOVER_Z], mat)
            if ep > 0.002 or er > 0.03 or not cell.ik.path_free(cell.d.qpos, cell.q_cmd, q_hi, n=20):
                continue
            down = straight(cell, [tcp0[0], tcp0[1], z], mat, 0.6, q_start=q_hi, ignore=ign)
            if not down:
                continue
            q_end, ep, _ = cell.plan_ik([tcp1[0], tcp1[1], z], mat, q0=down[-1], ignore=ign)
            push = straight(cell, [tcp1[0], tcp1[1], z], mat, 0.6, q_start=down[-1], ignore=ign,
                            q_goal=q_end if ep < 0.002 else None)
            if push:
                break
        else:
            continue
        cell.phase = "re-pick: no room for the fingers, slide the part out of the corner"
        cell.move_joint(q_hi, 0.8)
        cell.follow(down); cell.follow(push)
        vertical(cell, [tcp1[0], tcp1[1], HOVER_Z], mat, 0.5, q_hi)
        res["slid"] = res.get("slid", 0) + 1
        return True
    return False


def wrist_refine_rack(cell, refiner, rng, est):
    """Camera-centred wrist look at a part in the rack, then the refined estimate (None if not found)."""
    for ang in (0.0, np.pi / 2, np.pi / 4, -np.pi / 4):
        q_look = look_pose(cell, est["pos"][:2], down_pose_matrix(ang), cell.q_cmd)
        if q_look is not None:
            break
    else:
        return None
    cell.phase = "re-pick: wrist camera"
    cell.move_joint(q_look, 1.0)
    cell.wait(SETTLE + PERCEPTION_S)
    return refiner.refine(cell, rng, est, region="rack")


def repick(cell, refiner, rng, name, known, g, est, sx, sy, res):
    """Pick a misplaced part out of a rack compartment and put it into its own: the same steps as on the belt
    (camera-centred wrist look, grasp with the fingers clear of the walls, pad-force check, lift), then the same
    placement; if no grasp fits (part in a corner), first slide it out. True if it was put down in its compartment."""
    cell.phase = "re-pick: look at the part in the other compartment"
    est2 = wrist_refine_rack(cell, refiner, rng, est)
    if est2 is None:
        cell.repick_fail = "wrist refine failed"; return False
    cell.set_gripper(min(g["width"] + 0.012, MAX_OPEN), 0.3)
    plan = choose_grasp(cell, name, None, rng, est2)
    if plan is None:
        if not slide_from_wall(cell, refiner, rng, est2, known, res):
            cell.repick_fail = "no grasp, no slide"; return False
        est2 = wrist_refine_rack(cell, refiner, rng, est2)
        cell.set_gripper(min(g["width"] + 0.012, MAX_OPEN), 0.3)
        plan = None if est2 is None else choose_grasp(cell, name, None, rng, est2)
        if plan is None:
            cell.repick_fail = "no grasp after slide"; return False
    est, (tcp, ang, mat, q_hover, descent) = est2, plan
    cell.set_gripper(grasp_opening(cell, g, tcp, ang) or min(g["width"] + 0.03, MAX_OPEN), 0.0)
    cell.move_joint(q_hover, 0.5)
    cell.phase = "re-pick: grasp"
    cell.follow(descent)
    cell.wait(SETTLE)
    cell.set_gripper(0.0, 0.5)
    if cell.pad_forces()[0] < GRIP_FORCE_MIN or cell.finger_opening() < CLOSED_FRAC * g["width"]:
        cell.repick_fail = "grasp missed"
        cell.set_gripper(MAX_OPEN, 0.3); vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.6, q_hover); return False
    cell.phase = "re-pick: lift"
    vertical(cell, [tcp[0], tcp[1], HOVER_Z], mat, 0.7, q_hover)
    if cell.pad_forces()[0] < GRIP_FORCE_MIN:
        cell.repick_fail = "dropped on lift"; cell.set_gripper(MAX_OPEN, 0.3); return False
    off = mat.T @ (np.asarray(est["pos"], float) - tcp); off[1] = 0.0
    placed = plan_place(cell, name, g, ang, off, sx, sy)
    if placed is None:
        cell.repick_fail = "no place plan"; cell.set_gripper(MAX_OPEN, 0.3); return False
    plan_t, plan_d, ptcp, pm = placed
    cell.phase = "re-pick: into its own compartment"
    cell.follow(plan_t); cell.follow(plan_d)
    cell.wait(SETTLE)
    cell.set_gripper(min(g["width"] + 0.02, MAX_OPEN), 0.35)
    vertical(cell, [ptcp[0], ptcp[1], HOVER_Z], pm, 0.6, plan_t[-1])
    return True


def plan_place(cell, name, g, ang, off, sx, sy):
    """Transfer and placement plan for a held part (as in pick_and_place): straight line at hover height to above the
    compartment, then straight down. None if no finger angle works."""
    if g["axis"] == "any":
        cands = [wrap_half_pi(ang) + k * np.pi / 6 for k in range(-3, 3)]
    else:
        cands = [0.0, np.pi / 2, -np.pi / 2, np.pi]
    cands = sorted(cands, key=lambda a: abs(wrap_half_pi(a - ang)))
    target_part = np.array([sx, sy, P.SURFACE_Z + g["half_h"] + 0.004])
    ign = {cell.part_body[name]}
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
        if plan_t is None:                                                  # a joint move to above the compartment
            q_h, ep, er = cell.plan_ik(hover, pm, ignore=ign)
            if ep < 0.002 and er < 0.03 and cell.ik.path_free(cell.d.qpos, cell.q_cmd, q_h, n=30, ignore=ign):
                from sim.cell import CTRL_DT, min_jerk
                q0, n = cell.q_cmd.copy(), int(round(TRANSFER_S / CTRL_DT))
                plan_t = [q0 + min_jerk(k / n) * (q_h - q0) for k in range(1, n + 1)]
        if plan_t is None:
            continue
        q_low, ep, _ = cell.plan_ik(ptcp, pm, q0=plan_t[-1], ignore=ign)
        plan_d = straight(cell, ptcp, pm, 0.8, q_goal=q_low if ep < 0.002 else None, q_start=plan_t[-1], ignore=ign)
        if plan_d is not None:
            return plan_t, plan_d, ptcp, pm
    return None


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
