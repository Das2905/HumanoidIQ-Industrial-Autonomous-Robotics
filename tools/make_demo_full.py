"""Full demo video, phases 1-7: gripper design, workstation and G1, scripted pick-and-place, vision, defect inspection,
learned grasp, faults and recovery. Live segments run the real task code; every number on a results card is read
from the result files (results/*.txt) and labelled Sim or Calc.

    uv run python tools/make_demo_full.py      -> out/demo_full.mp4   (about 6 min of video, ~15 min to render)
"""
import argparse
import os
import re
import sys

import numpy as np
import mujoco
import imageio.v2 as iio
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from tools.make_demo import (W, H, FPS, F_T, F_H, F_B, F_S, BELT_SPEEDUP, card, slide, hold,  # noqa: E402
                             pdf_page_png, results_text)

WHITE, GREY, ACCENT, GREEN, RED = (255, 255, 255), (170, 180, 195), (255, 210, 120), (140, 230, 140), (255, 120, 110)
RACK_CAM = ("free", (0.24, -0.30, 0.80), 0.75, 120, -45)        # close-ups: (lookat, distance, azimuth, elevation)
BELT_CAM = ("free", (0.36, -0.06, 0.80), 0.85, 120, -45)


def res(name):
    return open(os.path.join(ROOT, "results", name)).read()


def all_row(name):
    """'k/n (lo-hi %)' from the 'all' row of a result file."""
    m = re.search(r"\nall\s+(\d+)/(\d+)\s+([\d.]+)-\s*([\d.]+) %", res(name))
    k, n = int(m.group(1)), int(m.group(2))
    pct = f"{100 * k / n:.1f}" if k == n or 100 * k / n < 99.95 else f"{100 * k / n:.2f}"   # never "100.0" for k < n
    return f"{k}/{n} = {pct} % (95 % CI {m.group(3)}-{m.group(4)} %)"


def grab(name, pattern):
    return re.search(pattern, res(name)).group(1)


class Live:
    """Frame callback: the cell from a scene camera, the wrist-camera inset, the segment title and the task phase."""
    def __init__(self, cell, writer, title, n_parts):
        self.cell, self.w, self.title, self.n = cell, writer, title, n_parts
        self.r = mujoco.Renderer(cell.m, H, W)
        self.ri = mujoco.Renderer(cell.m, H // 3, W // 3)
        self.next_t = 0.0
        self.camera, self.part, self.note, self.tally = "overview", "", "", []
        cell.frame_cb = self

    def frame(self):
        cell = self.cell
        speed = BELT_SPEEDUP if cell.phase.startswith("conveyor") else 1
        cam = self.camera
        if isinstance(cam, tuple):                                          # a free camera for close-ups
            _, look, dist, az, el = cam
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = look; cam.distance = dist; cam.azimuth = az; cam.elevation = el
        self.r.update_scene(cell.d, camera=cam); img = self.r.render()
        self.ri.update_scene(cell.d, camera="wrist_cam"); small = self.ri.render()
        pil = Image.fromarray(img); d = ImageDraw.Draw(pil, "RGBA")
        h, w = small.shape[:2]
        pil.paste(Image.fromarray(small), (W - w - 16, H - h - 16))
        d.rectangle([W - w - 18, H - h - 18, W - 14, H - 14], outline=WHITE, width=2)
        d.text((W - w - 12, H - h - 44), "wrist camera", font=F_S, fill=WHITE)
        d.rectangle([0, 0, W, 50], fill=(18, 22, 30, 210))
        d.text((18, 12), self.title, font=F_B, fill=WHITE)
        tally = f"placed {sum(r == 'placed' for r in self.tally)}/{self.n}"
        d.text((W - d.textlength(tally, font=F_B) - 18, 12), tally, font=F_B, fill=GREEN)
        d.rectangle([0, H - 92, 820, H], fill=(18, 22, 30, 200))
        head = f"part: {self.part}" + (f"   {self.note}" if self.note else "") if self.part else "waiting for the next part"
        d.text((18, H - 84), head, font=F_H, fill=WHITE)
        d.text((18, H - 46), cell.phase + (f"   ({speed}x speed)" if speed > 1 else "   (real time)"), font=F_B,
               fill=ACCENT)
        return np.asarray(pil)

    def __call__(self, cell):
        speed = BELT_SPEEDUP if cell.phase.startswith("conveyor") else 1
        if cell.t + 1e-9 < self.next_t:
            return
        self.next_t = cell.t + speed / FPS
        self.w.append_data(self.frame())

    def close(self):
        self.cell.frame_cb = None
        self.r.close(); self.ri.close()


def overlay(img, title, lines, top=False):
    """A camera image with a title bar and caption lines (the robot's own view, paused); captions at the bottom,
    or under the title bar with top=True."""
    pil = Image.fromarray(img).convert("RGB").resize((W, H)); d = ImageDraw.Draw(pil, "RGBA")
    d.rectangle([0, 0, W, 50], fill=(18, 22, 30, 220)); d.text((18, 12), title, font=F_B, fill=WHITE)
    y0 = 50 if top else H - 30 - 36 * len(lines)
    d.rectangle([0, y0, W, y0 + 30 + 36 * len(lines) - (10 if top else 0)], fill=(18, 22, 30, 200))
    for i, (t, col) in enumerate(lines):
        d.text((18, y0 + 10 + 36 * i), t, font=F_B, fill=col)
    return pil


def show_head_detection(est, writer, cell):
    """Phase 4: wrap PartNet so each estimate is shown on the head-camera image for 3 s (the robot's view)."""
    orig_capture, orig_estimate = est.cam.capture, est.estimate
    store = {}

    def capture(d, rng):
        rgb, depth = orig_capture(d, rng)
        store["rgb"] = rgb
        return rgb, depth

    def estimate(c, rng, name=None):
        e = orig_estimate(c, rng, name)
        if "rgb" in store and writer is not None:
            from perception.estimator import ROI
            u0, v0 = est.cam.roi(c.d, c)
            uv, _ = est.cam.project(c.d, e["pos"])
            pil = overlay(store["rgb"], "Phase 4  |  head camera: PartNet finds the part (the robot's view)",
                          [(f"class: {e['name']}  ({100 * e.get('conf', 1):.1f} % confidence)   "
                            f"heading {np.degrees(e['yaw']):.0f} deg", WHITE),
                           ("yellow: the region the network looks at;  red: its part centre and heading", ACCENT)],
                          top=True)
            d = ImageDraw.Draw(pil)
            d.rectangle([u0, v0, u0 + ROI, v0 + ROI], outline=(255, 210, 0), width=3)
            r = 9
            d.ellipse([uv[0] - r, uv[1] - r, uv[0] + r, uv[1] + r], outline=(255, 40, 40), width=4)
            ax = np.array([np.cos(e["yaw"]), np.sin(e["yaw"])]) * 0.03
            uv2, _ = est.cam.project(c.d, np.r_[e["pos"][:2] + ax, e["pos"][2]])
            d.line([tuple(uv), tuple(uv2)], fill=(255, 40, 40), width=4)
            hold(writer, np.asarray(pil), 3.0)
        return e

    est.cam.capture, est.estimate = capture, estimate


def show_inspection(est, writer):
    """Phase 5: wrap the inspector so each verdict is shown on the wrist-camera image for 3 s."""
    ins = est.inspector
    orig = ins.inspect

    def inspect(c, rng, e, last):
        v = orig(c, rng, e, last)
        bad = v["defective"]
        pil = overlay(last[0], "Phase 5  |  wrist camera: InspectNet checks the part",
                      [(f"verdict: {v['label']}   (p defective {v['p_defect']:.2f})", RED if bad else GREEN),
                       ("defective -> reject bin" if bad else "good -> its rack compartment", ACCENT)])
        hold(writer, np.asarray(pil), 3.0)
        return v

    ins.inspect = inspect


def segment(writer, title, parts, seed, perception="truth", wrist=True, defects=None, fault=None, policy=False,
            cameras=("overview", "front"), notes=None, show_net=False, show_inspect=False):
    """One live run of the real task code on a fresh cell (as in the trials and benches)."""
    from sim.cell import Cell
    from sim.faults import Faults
    from sim.pick_place import start_episode, pick_and_place, clear_part
    cell = Cell(); cell.grasp_policy = None
    est = None
    if perception != "truth":
        from perception.estimator import ESTIMATORS
        est = ESTIMATORS[perception](cell, np.random.default_rng(0), wrist=wrist)
        est.rng = np.random.default_rng(seed + 1_000_000); est.new_robot(est.rng)
        if defects:
            from perception.inspect import Inspector
            est.inspector = Inspector()
            if show_inspect:
                show_inspection(est, writer)
        if show_net:
            show_head_detection(est, writer, cell)
    if policy:
        from rl.policy import GraspPolicy
        cell.grasp_policy = GraspPolicy(cell, np.random.default_rng(seed + 4_000_000))
    cell.faults, cell.retries = None, 0
    if fault == "slip":
        class FirstLiftSlips(Faults):
            lifts = 0

            def draw(self, kind):
                if kind != "slip":
                    return False
                self.lifts += 1
                return self.lifts == 1
        cell.faults, cell.retries = FirstLiftSlips(cell, np.random.default_rng(seed + 3_000_000)), 2
    elif fault == "misplace":
        cell.faults, cell.retries = Faults(cell, np.random.default_rng(seed + 3_000_000), rates={"misplace": 1.0}), 2
    live = Live(cell, writer, title, len(parts))
    rng = np.random.default_rng(seed)
    start_episode(cell)
    out = []
    for k, n in enumerate(parts):
        live.camera = cameras[k % len(cameras)]
        live.part, live.note = n, (notes or {}).get(n, "")
        if defects and n in defects:
            cell.defects.apply(n, defects[n], np.random.default_rng(seed + 2_000_000))
        r = pick_and_place(cell, n, rng, None, estimator=est)
        live.tally.append(r["result"])
        cell.phase = f"result: {r['result']}" + (f", {r['place_err_mm']} mm from the compartment centre"
                                                  if r.get("place_err_mm") is not None else "")
        cell.wait(1.5)
        if r["result"] not in ("placed", "wrong_slot", "rejected"):
            clear_part(cell, n)
        out.append(r)
    live.close()
    print(title, [(r["part"], r["result"]) for r in out], flush=True)
    return out


def still(camera):
    """A rendered still of the empty workstation."""
    from sim.cell import Cell
    from sim.pick_place import start_episode
    cell = Cell(); start_episode(cell)
    r = mujoco.Renderer(cell.m, H, W); r.update_scene(cell.d, camera=camera); img = r.render(); r.close()
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "out", "demo_full.mp4"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = os.path.join(ROOT, "out", "demo_full_tmp"); os.makedirs(tmp, exist_ok=True)
    R = results_text()
    w = iio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)

    hold(w, card([("HumanoidIQ", F_T, WHITE),
                  ("A Unitree G1 humanoid sorts parts from a conveyor into a rack", F_H, WHITE),
                  ("phases 1-7: gripper design, workstation, pick-and-place, vision, inspection, learned grasp,",
                   F_B, GREY),
                  ("faults and recovery", F_B, GREY),
                  ("All results are simulation (Sim) or hand calculation (Calc); nothing is measured on hardware",
                   F_S, ACCENT)]), 5)

    # ---- phase 1: the gripper
    hold(w, card([("Phase 1  |  The gripper", F_H, WHITE),
                  ("own two-finger parallel gripper on the G1's wrist, CAD scripted in Python", F_B, GREY)]), 2.5)
    asm = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-000_assembly.pdf"), os.path.join(tmp, "asm.png"))
    hold(w, slide(asm, "Phase 1  |  Assembly drawing HIQ-G-000",
                  f"Lead screw Tr8x1.5 RH/LH, MGN9 guide, maxon Ø16 gearmotor, self-locking. {R['mass']:.0f} g (CAD)."), 5)
    jaw = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-008_jaw.pdf"), os.path.join(tmp, "jaw.png"))
    hold(w, slide(jaw, "Phase 1  |  Part drawing: jaw HIQ-G-008 (one of 9 part drawings)",
                  "Generated from the CAD: first-angle views, ISO 2768-mK, hole tables, materials, masses."), 4)
    hold(w, slide(os.path.join(ROOT, "results", "fea_finger.png"), "Phase 1  |  FEA of the jaw under the 40 N clamp",
                  f"Peak von Mises {R['fea_vm']:.1f} MPa in the root fillet, margin {R['fea_margin']:.0f} to yield "
                  "(Sim, FEA)."), 4.5)
    hold(w, card([("Phase 1  |  Engineering calculations (Calc)", F_H, WHITE),
                  (f"{R['checks']} of {R['checks']} checks pass: grip force, lead screw, motor, gears,", F_B, GREY),
                  ("guide moments, finger, screws, G1 wrist load, conveyor drive", F_B, GREY),
                  ("results/calc_report.md", F_S, ACCENT)]), 4)

    # ---- phase 2: workstation and G1
    hold(w, np.asarray(overlay(still("overview"), "Phase 2  |  Workstation and G1 in MuJoCo",
                               [("conveyor with stop zone, 6-compartment rack, reject bin; G1 from MuJoCo Menagerie, "
                                 "legs fixed", WHITE),
                                ("stop zone and rack placed inside the right arm's top-down reach "
                                 "(400 000 sampled postures, Sim)", ACCENT)])), 5)

    # ---- phase 3: scripted pick-and-place
    hold(w, card([("Phase 3  |  Scripted pick-and-place", F_H, WHITE),
                  ("collision-checked IK, straight-line moves, part poses from the simulator", F_B, GREY)]), 3)
    segment(w, "Phase 3  |  scripted grasp, part poses from the simulator (Sim)", ["gear", "shaft"], 1000)
    hold(w, card([("Phase 3 results (Sim, 500 episodes x 5 parts)", F_H, WHITE),
                  (all_row("pick_place_ground_truth.txt") + " placed", F_H, GREEN),
                  (f"placement error median {grab('pick_place_ground_truth.txt', r'median ([0-9.]+) mm')} mm; "
                   f"cycle time median {grab('pick_place_ground_truth.txt', r'placed parts: median ([0-9.]+) s')} s",
                   F_B, GREY),
                  (f"peak G1 wrist torque {R['wrist']:.1f} N*m (limit 5 N*m)", F_B, GREY)]), 5)

    # ---- phase 4: vision
    hold(w, card([("Phase 4  |  Vision", F_H, WHITE),
                  ("head camera: PartNet (PyTorch) finds class, centre and heading;", F_B, GREY),
                  ("a second look with the wrist camera corrects the position before the grasp", F_B, GREY)]), 3.5)
    segment(w, "Phase 4  |  PartNet on the head camera + wrist-camera look (Sim)", ["bearing", "housing"], 1001,
            perception="net", show_net=True)
    cn = "pick_place_camera_net.txt"
    hold(w, card([("Phase 4 results (Sim, 500 episodes x 5 parts)", F_H, WHITE),
                  ("PartNet + wrist look: " + all_row(cn), F_B, GREEN),
                  ("classical depth-rule baseline: " + all_row("pick_place_camera_classical.txt"), F_B, GREY),
                  (f"centre error: head camera median {grab(cn, r'head camera:\s+median ([0-9.]+) mm')} mm, "
                   f"after the wrist look {grab(cn, r'wrist camera\): median ([0-9.]+) mm')} mm", F_B, GREY),
                  ("includes the head camera's calibration error (1 mm, 0.25 deg)", F_S, ACCENT)]), 6)

    # ---- phase 5: defect inspection
    hold(w, card([("Phase 5  |  Defect inspection", F_H, WHITE),
                  ("InspectNet checks every part in the wrist-camera look; defective parts go to the reject bin",
                   F_B, GREY)]), 3.5)
    segment(w, "Phase 5  |  InspectNet on the wrist camera (Sim)", ["gear", "bolt"], 1002, perception="net",
            defects={"gear": "broken_tooth", "bolt": "ok"}, show_inspect=True,
            notes={"gear": "(made defective: broken tooth)", "bolt": "(good part)"})
    dn = "pick_place_camera_net_defects20.txt"
    hold(w, card([("Phase 5 results (Sim, 500 episodes x 5 parts, 20 % defective)", F_H, WHITE),
                  ("handled right: " + all_row(dn), F_B, GREEN),
                  (f"defective parts caught {grab(dn, r'defective parts flagged\s+(\d+/\d+)')}; good parts "
                   f"rejected {grab(dn, r'good parts flagged\s+(\d+/\d+)')}", F_B, GREY),
                  ("defects: broken tooth, missing hole, short bolt, open shield, corrosion", F_S, ACCENT)]), 6)

    # ---- phase 6: learned grasp
    hold(w, card([("Phase 6  |  Learned grasp (reinforcement learning)", F_H, WHITE),
                  ("SAC policy on the wrist camera's depth image: closed-loop grasp from the head estimate alone",
                   F_B, GREY)]), 3.5)
    hold(w, slide(os.path.join(ROOT, "docs", "images", "training_curves.png"), "Phase 6  |  Training (Sim)",
                  "PartNet and InspectNet training, SAC success vs training steps."), 6)
    segment(w, "Phase 6  |  SAC grasp policy, head camera only (Sim)", ["gear", "housing"], 1003, perception="net",
            wrist=False, policy=True)
    sn = "pick_place_camera_net_head_only_sac.txt"
    ev = res("rl_grasp_eval.txt")
    sac8 = re.search(r"start error 8 mm.*?SAC policy[^\n]*?(\d+/\d+ = +[\d.]+ %)", ev, re.S).group(1)
    scr8 = re.search(r"start error 8 mm.*?scripted, from the head estimate\s+(\d+/\d+ = +[\d.]+ %)", ev, re.S).group(1)
    hold(w, card([("Phase 6 results (Sim)", F_H, WHITE),
                  ("on the G1, head camera only: " + all_row(sn), F_B, GREEN),
                  (f"grasp environment, 8 mm start error: SAC {' '.join(sac8.split())}, "
                   f"scripted {' '.join(scr8.split())}", F_B, GREY),
                  ("one training run; trained in the floating-gripper environment", F_S, ACCENT)]), 6)

    # ---- phase 7: faults and recovery
    hold(w, card([("Phase 7  |  Faults and recovery", F_H, WHITE),
                  ("injected faults: nudges, grip slips, knocks; pad force sensors detect a drop,", F_B, GREY),
                  ("the head camera finds the part again, the robot fixes its pose and retries", F_B, GREY)]), 4)
    segment(w, "Phase 7  |  grip slip forced on the first lift (Sim)", ["gear"], 24, perception="net", fault="slip",
            cameras=(BELT_CAM,), notes={"gear": "(the grip will slip)"})
    segment(w, "Phase 7  |  grip slip forced on the first lift (Sim)", ["shaft"], 46, perception="net", fault="slip",
            cameras=(BELT_CAM,), notes={"shaft": "(the grip will slip)"})
    segment(w, "Phase 7  |  part moved into the wrong compartment (test fault, Sim)", ["housing"], 9,
            perception="net", fault="misplace", cameras=(RACK_CAM,), notes={"housing": "(will be misplaced)"})
    hold(w, card([("Phase 7 results (Sim)", F_H, WHITE),
                  ("full trial, faults + recovery, 500 x 5: " + all_row("pick_place_camera_net_faults_recovery2.txt"),
                   F_B, GREEN),
                  ("without recovery: " + all_row("pick_place_camera_net_faults.txt"), F_B, GREY),
                  ("forced slip, 100 per part: " + all_row("recovery_bench.txt"), F_B, GREY),
                  ("misplaced part re-picked, 100 per part: " + all_row("recovery_bench_misplace.txt"), F_B, GREY),
                  (f"failures the robot did not notice: "
                   f"{grab('pick_place_camera_net_faults_recovery2.txt', r'silent\): (\d+ of \d+)')}", F_B, GREY)]), 7)
    hold(w, card([("How much do the results depend on the contact physics?", F_H, WHITE),
                  ("random friction, part mass and contact softness in every episode:", F_B, GREY),
                  ("forced slip: " + all_row("recovery_bench_physics.txt"), F_B, GREEN),
                  ("misplaced part: " + all_row("recovery_bench_misplace_physics.txt"), F_B, GREEN),
                  ("a sensitivity check inside the simulation, not a substitute for hardware tests", F_S, ACCENT)]), 6)

    hold(w, card([("HumanoidIQ", F_T, WHITE),
                  ("CAD, drawings, calculations, simulation, models and results:", F_B, GREY),
                  ("github.com/Das2905/HumanoidIQ-Industrial-Autonomous-Robotics", F_H, ACCENT),
                  ("Sim and Calc only; nothing has been built or measured on hardware", F_S, GREY)]), 5)
    w.close()
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
