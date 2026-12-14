"""Full demo video, phases 1-7: gripper design, workstation and G1, scripted pick-and-place, vision, defect inspection,
learned grasp, faults and recovery. Live segments run the real task code; every number on a results card is read
from the result files (results/*.txt) and labelled Sim or Calc.

    uv run python tools/make_demo_full.py      -> out/demo_full.mp4   (about 6.5 min of video, ~30 min to render)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import mujoco
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402

W, H, FPS = 1280, 720, 25
FONT_DIR = os.path.join(os.path.dirname(__import__("matplotlib").__file__), "mpl-data", "fonts", "ttf")
BELT_SPEEDUP = 4                       # belt travel is shown faster; the robot's motion is real time


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


F_T, F_H, F_B, F_S = font(44, True), font(26, True), font(22), font(17)


def card(lines, bg=(18, 22, 30)):
    """A text card: lines of (text, font, colour)."""
    img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
    y = H // 2 - sum(f.size + 18 for _, f, _ in lines) // 2
    for text, f, col in lines:
        w = d.textlength(text, font=f)
        d.text(((W - w) / 2, y), text, font=f, fill=col); y += f.size + 18
    return np.asarray(img)


def slide(path, title, caption):
    """A still (drawing page, plot) letterboxed into the frame, with a title bar and a caption."""
    img = Image.new("RGB", (W, H), (245, 245, 245))
    pic = Image.open(path).convert("RGB")
    box_w, box_h = W - 60, H - 150
    s = min(box_w / pic.width, box_h / pic.height)
    pic = pic.resize((int(pic.width * s), int(pic.height * s)), Image.LANCZOS)
    img.paste(pic, ((W - pic.width) // 2, 70 + (box_h - pic.height) // 2))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 56], fill=(18, 22, 30)); d.text((24, 13), title, font=F_H, fill=(255, 255, 255))
    d.text((24, H - 60), caption, font=F_B, fill=(30, 30, 30))
    return np.asarray(img)


def hold(writer, frame, seconds):
    for _ in range(int(seconds * FPS)):
        writer.append_data(frame)


def pdf_page_png(pdf, png, width=1800):
    import pymupdf
    page = pymupdf.open(pdf)[0]
    page.get_pixmap(matrix=pymupdf.Matrix(width / page.rect.width, width / page.rect.width)).save(png)
    return png


def results_text():
    txt = open(os.path.join(ROOT, "results", "pick_place_ground_truth.txt")).read()
    allrow = re.search(r"all\s+(\d+)/(\d+)\s+([\d.]+)-([\d.]+) %", txt)
    err = re.search(r"median ([\d.]+) mm, 95th percentile ([\d.]+) mm, max ([\d.]+) mm", txt)
    cyc = re.search(r"placed parts: median ([\d.]+) s", txt)
    loads = json.load(open(os.path.join(ROOT, "results", "sim_loads.json")))
    calc = json.load(open(os.path.join(ROOT, "results", "calc.json")))
    fea = json.load(open(os.path.join(ROOT, "results", "fea_finger.json")))
    mp = json.load(open(os.path.join(ROOT, "cad", "mass_properties.json")))
    return dict(placed=allrow.group(1), total=allrow.group(2), ci=f"{allrow.group(3)}-{allrow.group(4)} %",
                err_med=err.group(1), err_95=err.group(2), cycle=cyc.group(1),
                wrist=max(loads["wrist_torque_nm"].values()), checks=sum(v.get("ok", False) for v in calc.values()
                                                                          if isinstance(v, dict)),
                fea_vm=fea["vm_max_mpa"], fea_margin=fea["margin_to_yield"], mass=mp["total_kg"] * 1000)


WHITE, GREY, ACCENT, GREEN, RED = (255, 255, 255), (170, 180, 195), (255, 210, 120), (140, 230, 140), (255, 120, 110)
# what each step of the task means, in plain words (first match on the robot's own step label)
PLAIN = [
    ("conveyor", "The conveyor brings the next part to the stop"),
    ("perception: head camera", "The robot looks at the part with the camera in its head"),
    ("perception: wrist camera (inspection)", "Close look with the wrist camera: where exactly is the part, and is it damaged?"),
    ("perception: wrist camera", "Close look with the camera on its wrist: where exactly is the part?"),
    ("plan grasp", "It works out how to move the arm without hitting anything"),
    ("approach", "The open hand moves above the part"),
    ("grasp: learned", "A trained AI policy steers the fingers, using the wrist camera"),
    ("grasp", "The fingers close and squeeze the part"),
    ("lift", "The part is lifted; force sensors in the fingers check it is still held"),
    ("transfer: defective", "The part is defective: it goes to the red reject bin"),
    ("transfer", "The part is carried to its own compartment in the rack"),
    ("place", "The part is set down in its compartment"),
    ("release into the bin", "The defective part is dropped into the reject bin"),
    ("release", "The fingers open; the hand goes back to its start position"),
    ("check: flagged", "The camera did not see the part where it should be: look again from higher up"),
    ("check: look for", "Where did the part go? The robot searches the rack"),
    ("check", "The wrist camera checks the part is in the right compartment"),
    ("recovery after dropped", "The part fell out of the hand! The robot noticed it and searches for it"),
    ("recovery after", "The grasp failed: the robot looks for the part again"),
    ("recovery: head camera", "The head camera searches the whole conveyor for the dropped part"),
    ("recovery: belt brings", "The conveyor brings the part back to the robot"),
    ("recovery: belt runs back", "The conveyor runs backwards to free the part from the end wall"),
    ("recovery: the part stands", "The part landed on its edge: the robot pushes it flat so it can grip it"),
    ("recovery: shaft at the side", "The shaft lies against the side wall: no room for a finger"),
    ("recovery: roll", "So the robot rolls it away from the wall with one finger"),
    ("recovery: no grasp", "No grip fits here: the robot takes a closer look"),
    ("re-pick: no room", "The part is jammed in a corner: one finger pushes it out first"),
    ("re-pick: into its own", "The part goes into its own compartment"),
    ("re-pick", "The part is in the wrong compartment: the robot picks it up again"),
    ("result: placed", "Done: the part is in its own compartment"),
    ("result: rejected", "Done: the defective part is in the reject bin"),
    ("result", "Done"),
]


def wrap(d, text, font, width):
    """Split text into lines no wider than `width` pixels."""
    out, line = [], ""
    for word in text.split():
        t = (line + " " + word).strip()
        if d.textlength(t, font=font) <= width or not line:
            line = t
        else:
            out.append(line); line = word
    return out + [line]


def plain(phase):
    for key, text in PLAIN:
        if phase.startswith(key):
            return text
    return ""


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
        ring = self.project(cell) if self.part else None
        self.ri.update_scene(cell.d, camera="wrist_cam"); small = self.ri.render()
        pil = Image.fromarray(img); d = ImageDraw.Draw(pil, "RGBA")
        if ring is not None:                                                # the part the robot works on
            (u, v), rad = ring
            d.ellipse([u - rad, v - rad, u + rad, v + rad], outline=(255, 230, 0, 255), width=4)
            d.text((u + rad + 6, v - rad - 4), self.part, font=F_B, fill=(255, 230, 0))
        h, w = small.shape[:2]
        pil.paste(Image.fromarray(small), (W - w - 16, H - h - 16))
        d.rectangle([W - w - 18, H - h - 18, W - 14, H - 14], outline=WHITE, width=2)
        d.text((W - w - 12, H - h - 44), "wrist camera (D405)", font=F_S, fill=WHITE)
        d.rectangle([0, 0, W, 50], fill=(18, 22, 30, 210))
        d.text((18, 12), self.title, font=F_B, fill=WHITE)
        tally = f"placed {sum(r == 'placed' for r in self.tally)}/{self.n}"
        d.text((W - d.textlength(tally, font=F_B) - 18, 12), tally, font=F_B, fill=GREEN)
        lines = wrap(d, plain(cell.phase) or cell.phase, F_H, W - w - 60)
        top = H - 92 - 34 * len(lines)
        d.rectangle([0, top, W - w - 26, H], fill=(18, 22, 30, 215))
        for i, t in enumerate(lines):
            d.text((18, top + 8 + 34 * i), t, font=F_H, fill=WHITE)
        head = f"part: {self.part}" + (f"  {self.note}" if self.note else "") if self.part else ""
        d.text((18, H - 74), head, font=F_B, fill=(255, 230, 0))
        d.text((18, H - 40), f"robot step: {cell.phase}" + (f"   ({speed}x speed)" if speed > 1 else "   (real time)"),
               font=F_S, fill=GREY)
        return np.asarray(pil)

    def project(self, cell):
        """Pixel position and ring radius of the current part in the main view (None if out of view or parked)."""
        p, _ = cell.part_pose(self.part)
        if p[2] < P.SURFACE_Z - 0.05 or p[2] > 1.5:
            return None
        c, c1 = self.r.scene.camera[0], self.r.scene.camera[1]
        pos = (np.array(c.pos) + np.array(c1.pos)) / 2                      # mono view: between the two eyes
        fwd, up = np.array(c.forward), np.array(c.up)
        right = np.cross(fwd, up)
        v = np.asarray(p) - pos; z = v @ fwd
        if z < 0.05:
            return None
        x, y = (v @ right) * c.frustum_near / z, (v @ up) * c.frustum_near / z
        hh = (c.frustum_top - c.frustum_bottom) / 2
        hw = c.frustum_width or hh * W / H                                  # 0: MuJoCo takes it from the aspect
        u = W / 2 * (1 + (x - c.frustum_center) / hw)
        vv = H / 2 * (1 - (y - (c.frustum_top + c.frustum_bottom) / 2) / hh)
        rad = max(14.0, 0.035 * c.frustum_near / z / hh * H / 2)
        if not (0 <= u < W and 50 <= vv < H - 120):
            return None
        return (u, vv), rad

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
            pil = overlay(store["rgb"], "Step 4  |  head camera: PartNet finds the part (the robot's view)",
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
        pil = overlay(last[0], "Step 5  |  wrist camera: InspectNet checks the part",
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


def to_pixel(r, p):
    """Pixel (u, v) of world point p in the renderer's last scene (mono view between the two eyes)."""
    c, c1 = r.scene.camera[0], r.scene.camera[1]
    pos = (np.array(c.pos) + np.array(c1.pos)) / 2
    fwd, up = np.array(c.forward), np.array(c.up); right = np.cross(fwd, up)
    v = np.asarray(p) - pos; z = v @ fwd
    x, y = (v @ right) * c.frustum_near / z, (v @ up) * c.frustum_near / z
    hh = (c.frustum_top - c.frustum_bottom) / 2; hw = c.frustum_width or hh * W / H
    return W / 2 * (1 + (x - c.frustum_center) / hw), H / 2 * (1 - (y - (c.frustum_top + c.frustum_bottom) / 2) / hh)


def gripper_closeup():
    """A close-up of the gripper on the robot's wrist, ready pose, with the wrist camera and the fingers labelled."""
    from sim.cell import Cell
    from sim.pick_place import start_episode
    cell = Cell(); start_episode(cell)
    m, d = cell.m, cell.d
    g = d.xpos[m.body("gripper").id]; cam_p = d.cam_xpos[m.camera("wrist_cam").id]
    tcp, _ = cell.tcp()
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (g + tcp) / 2; cam.distance = 0.42; cam.azimuth = 200; cam.elevation = -12
    r = mujoco.Renderer(m, H, W); r.update_scene(d, camera=cam); img = r.render()
    uc, vc = to_pixel(r, cam_p); ut, vt = to_pixel(r, tcp); r.close()
    pil = Image.fromarray(img); dr = ImageDraw.Draw(pil, "RGBA")
    for (u, v), text, (tx, ty) in (((uc, vc), "wrist camera: Intel RealSense D405 (58 g) on its bracket", (60, 120)),
                                   ((ut, vt), "fingers (the tool centre point between the pads)", (60, H - 200))):
        dr.line([(tx + 10, ty + 34), (u, v)], fill=(255, 230, 0), width=3)
        dr.ellipse([u - 7, v - 7, u + 7, v + 7], outline=(255, 230, 0), width=3)
        dr.rectangle([tx - 8, ty - 6, tx + dr.textlength(text, font=F_B) + 8, ty + 34], fill=(18, 22, 30, 215))
        dr.text((tx, ty), text, font=F_B, fill=(255, 230, 0))
    return np.asarray(pil)


def counts(name):
    """(k, n, percent text) from the 'all' row of a result file."""
    m = re.search(r"\nall\s+(\d+)/(\d+)", res(name))
    k, n = int(m.group(1)), int(m.group(2))
    pct = f"{100 * k / n:.1f}" if k == n or 100 * k / n < 99.95 else f"{100 * k / n:.2f}"
    return k, n, pct


def plain_row(name, what="ended up in the right place"):
    k, n, pct = counts(name)
    return f"{k} of {n} {what}  ({pct} %)"


def explain(title, sections, seconds, writer):
    """A plain-language card: a title and labelled paragraphs, left-aligned and wrapped."""
    img = Image.new("RGB", (W, H), (18, 22, 30)); d = ImageDraw.Draw(img)
    x0, width = 110, W - 220
    blocks = [(lab, wrap(d, text, F_B, width)) for lab, text in sections]
    total = 70 + sum(30 + 30 * len(ls) + 18 for _, ls in blocks)
    y = (H - total) // 2
    d.text((x0, y), title, font=F_T, fill=WHITE); y += 70
    for lab, ls in blocks:
        d.text((x0, y), lab, font=F_H, fill=ACCENT); y += 34
        for t in ls:
            d.text((x0, y), t, font=F_B, fill=(225, 230, 238)); y += 30
        y += 18
    hold(writer, np.asarray(img), seconds)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "out", "demo_full.mp4"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = os.path.join(ROOT, "out", "demo_full_tmp"); os.makedirs(tmp, exist_ok=True)
    R = results_text()
    w = iio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)

    hold(w, card([("HumanoidIQ", F_T, WHITE),
                  ("A humanoid robot that sorts factory parts", F_H, WHITE),
                  ("Unitree G1 with a gripper of my own design, in a physics simulation", F_B, GREY),
                  ("Everything shown is simulated (Sim) or hand-calculated (Calc); nothing was built", F_S, ACCENT)]),
         4)
    explain("What happens in this video", [
        ("The task", "Parts (a gear, a ball bearing, a shaft, a bolt and a bearing housing) arrive one by one on a "
                     "conveyor. The robot picks up each part and puts it into its own compartment of a rack."),
        ("Seven steps", "1 design the gripper, 2 build the workstation, 3 pick and place, 4 let the robot see, "
                        "5 let it find damaged parts, 6 let it learn to grasp, 7 let it recover when things go "
                        "wrong."),
        ("How to read the screen", "The big white line says what the robot is doing. A yellow circle marks the "
                                   "part. The small picture at the bottom right is the camera on the robot's "
                                   "wrist.")], 13, w)

    # ---- phase 1: the gripper
    explain("Step 1: the gripper", [
        ("The problem", "The robot's own hand is not made for precise factory grips."),
        ("What I did", "I designed a two-finger gripper for its wrist: a small motor turns a screw that moves both "
                       "fingers together and squeezes a part with 40 newtons (about 4 kg of force). A small depth "
                       "camera (Intel RealSense D405) sits on top on an aluminium bracket, looking past the fingers."),
        ("Watch for", "The engineering drawings, generated from the CAD model, and a stress simulation that shows "
                      "the finger is strong enough.")], 11, w)
    asm = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-000_assembly.pdf"), os.path.join(tmp, "asm.png"))
    hold(w, slide(asm, "Step 1  |  The gripper: assembly drawing",
                  f"Motor, screw and a linear guide move both fingers. It weighs {R['mass']:.0f} g (CAD)."), 5)
    jaw = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-008_jaw.pdf"), os.path.join(tmp, "jaw.png"))
    hold(w, np.asarray(overlay(gripper_closeup(), "Step 1  |  The gripper on the robot's wrist (Sim)",
                               [("On top: a small depth camera that looks past the fingers at the part.", WHITE),
                                (f"Gripper with camera and bracket: {R['mass']:.0f} g (CAD)", ACCENT)])), 6)
    br = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-012_camera_bracket.pdf"), os.path.join(tmp, "br.png"))
    hold(w, slide(br, "Step 1  |  Drawing of the camera bracket",
                  "An aluminium angle: two screws into the gripper cover, two into the back of the camera."), 4)
    hold(w, slide(jaw, "Step 1  |  Drawing of one finger (one of 10 part drawings)",
                  "Every part has a drawing a workshop could make it from."), 4)
    hold(w, slide(os.path.join(ROOT, "results", "fea_finger.png"), "Step 1  |  Is the finger strong enough?",
                  f"Stress simulation at full grip: the highest stress is {R['fea_margin']:.0f} times below what "
                  "the aluminium can take (Sim)."), 5)
    hold(w, card([("Step 1  |  Engineering calculations (Calc)", F_H, WHITE),
                  (f"all {R['checks']} checks pass: grip force, motor, screw, gears, guide, finger, screws,", F_B, GREY),
                  ("the camera bracket and its screws, the load on the robot's wrist, and the conveyor drive",
                   F_B, GREY)]), 4)

    # ---- phase 2: workstation and G1
    explain("Step 2: the workstation", [
        ("The problem", "The robot stands still and its arm can only reach so far."),
        ("What I did", "I built the workstation in the MuJoCo physics simulator and placed everything where the "
                       "right arm can reach it, after testing 400 000 arm positions."),
        ("Watch for", "The blue conveyor, the orange rack with six compartments and the red reject bin.")], 10, w)
    hold(w, np.asarray(overlay(still("overview"), "Step 2  |  The workstation in the simulator",
                               [("blue: conveyor   orange: rack (one compartment per part)   red: reject bin", WHITE),
                                ("the robot's legs are fixed; it works with its right arm", ACCENT)])), 5)

    # ---- phase 3: scripted pick-and-place
    explain("Step 3: pick and place", [
        ("The problem", "Move each part from the conveyor into its compartment without hitting anything."),
        ("What I did", "Here the simulator tells the robot exactly where the part is. The robot plans arm motions "
                       "that avoid the conveyor, the rack and its own body."),
        ("Watch for", "Grasp, lift, carry, set down: then the next part.")], 9, w)
    segment(w, "Step 3  |  Pick and place, part position given by the simulator (Sim)", ["gear", "shaft"], 1000)
    gt = "pick_place_ground_truth.txt"
    hold(w, card([("Step 3 result (Sim)", F_H, WHITE),
                  ("tested on 2500 parts (500 runs of all five parts):", F_B, GREY),
                  (plain_row(gt), F_H, GREEN),
                  (f"typical error {grab(gt, r'median ([0-9.]+) mm')} mm from the compartment centre; "
                   f"{grab(gt, r'placed parts: median ([0-9.]+) s')} s per part", F_B, GREY)]), 6)

    # ---- phase 4: vision
    explain("Step 4: the robot learns to see", [
        ("The problem", "In a real factory nobody tells the robot where the part is."),
        ("What I did", "A neural network looks at the image from the head camera and finds the part: which part "
                       "it is, where it is and which way it points. Then the robot takes a second, close look with "
                       "its wrist camera, which corrects the position to about 1 mm."),
        ("Watch for", "The robot's own view: the yellow box is where the network looks, the red circle is where it "
                      "thinks the part is.")], 13, w)
    segment(w, "Step 4  |  The robot finds the parts with its cameras (Sim)", ["bearing", "housing"], 1001,
            perception="net", show_net=True)
    cn = "pick_place_camera_net.txt"
    hold(w, card([("Step 4 result (Sim)", F_H, WHITE),
                  ("with the cameras and the neural network, on 2500 parts:", F_B, GREY),
                  (plain_row(cn), F_H, GREEN),
                  (f"a simple rule-based vision method for comparison: {counts('pick_place_camera_classical.txt')[2]} %",
                   F_B, GREY),
                  (f"position error: {grab(cn, r'head camera:  median ([0-9.]+) mm')} mm from the head camera, "
                   f"{grab(cn, r'wrist camera.: median ([0-9.]+) mm')} mm after the close look", F_B, GREY)]), 7)

    # ---- phase 5: defect inspection
    explain("Step 5: finding damaged parts", [
        ("The problem", "A damaged part must not go into the rack."),
        ("What I did", "A second neural network checks every part in the wrist-camera image. Damaged parts go to "
                       "the red reject bin instead of the rack."),
        ("Watch for", "A gear with a broken tooth goes to the bin; a good bolt goes to the rack. The robot shows "
                      "its verdict on the camera image.")], 11, w)
    segment(w, "Step 5  |  The robot checks each part for damage (Sim)", ["gear", "bolt"], 1002, perception="net",
            defects={"gear": "broken_tooth", "bolt": "ok"}, show_inspect=True,
            notes={"gear": "(damaged on purpose: broken tooth)", "bolt": "(good part)"})
    dn = "pick_place_camera_net_defects20.txt"
    hold(w, card([("Step 5 result (Sim)", F_H, WHITE),
                  ("2500 parts, one in five damaged (broken tooth, missing hole, too short, corroded ...):", F_B, GREY),
                  (f"damaged parts caught: {grab(dn, r'defective parts flagged\s+(\d+/\d+)').replace('/', ' of ')}",
                   F_H, GREEN),
                  (f"good parts wrongly rejected: {grab(dn, r'good parts flagged\s+(\d+/\d+)').replace('/', ' of ')}",
                   F_B, GREY)]), 7)

    # ---- phase 6: learned grasp
    explain("Step 6: the robot learns to grasp", [
        ("The problem", "Without the close look, the head camera is a few millimetres off, and a fixed grasp "
                        "sometimes misses."),
        ("What I did", "With reinforcement learning (trial and error over tens of thousands of simulated grasps) the robot "
                       "learned to steer its fingers with the wrist camera while it closes them."),
        ("Watch for", "The training curves climbing, then grasps by the learned policy, from the head camera "
                      "alone.")], 11, w)
    hold(w, slide(os.path.join(ROOT, "docs", "images", "training_curves.png"), "Step 6  |  Training (Sim)",
                  "Bottom right: how often the learned grasp succeeds as training goes on."), 6)
    segment(w, "Step 6  |  Grasps by the learned policy (Sim)", ["gear", "housing"], 1003, perception="net",
            wrist=False, policy=True)
    ev = res("rl_grasp_eval.txt")
    sac8 = re.search(r"start error 8 mm.*?SAC policy[^\n]*?\d+/\d+ = +([\d.]+) %", ev, re.S).group(1)
    scr8 = re.search(r"start error 8 mm.*?scripted, from the head estimate\s+\d+/\d+ = +([\d.]+) %", ev, re.S).group(1)
    hold(w, card([("Step 6 result (Sim)", F_H, WHITE),
                  ("learned grasp on the robot, head camera only:", F_B, GREY),
                  (plain_row("pick_place_camera_net_head_only_sac.txt"), F_H, GREEN),
                  (f"when the camera is 8 mm off: learned grasp {sac8} %, fixed grasp {scr8} %", F_B, GREY)]), 7)

    # ---- phase 7: faults and recovery
    explain("Step 7: when things go wrong", [
        ("The problem", "In real life a part slips out of the hand, gets knocked, or ends up in the wrong place."),
        ("What I did", "I cause these faults on purpose. Force sensors in the fingers tell the robot it has lost "
                       "the part; its cameras find it again. It fixes the part's position (pushes it flat, rolls "
                       "it, slides it out of a corner) and tries again."),
        ("Watch for", "Three cases: a gear slips and lands on its edge; a shaft slips and lands against the side "
                      "wall; a part ends up in the wrong compartment.")], 14, w)
    segment(w, "Step 7  |  Case 1: the gear slips out of the hand (Sim)", ["gear"], 33, perception="net",
            fault="slip", cameras=(BELT_CAM,), notes={"gear": "(the grip will slip on the first lift)"})
    segment(w, "Step 7  |  Case 2: the shaft slips out of the hand (Sim)", ["shaft"], 34, perception="net",
            fault="slip", cameras=(BELT_CAM,), notes={"shaft": "(the grip will slip on the first lift)"})
    segment(w, "Step 7  |  Case 3: the part is moved to the wrong compartment (Sim)", ["housing"], 9,
            perception="net", fault="misplace", cameras=(RACK_CAM,),
            notes={"housing": "(once it is put down, it is moved away as a test)"})
    fr = "pick_place_camera_net_faults_recovery2.txt"
    hold(w, card([("Step 7 result (Sim)", F_H, WHITE),
                  ("2500 parts with faults (slips, knocks, nudges):", F_B, GREY),
                  ("without recovery: " + plain_row("pick_place_camera_net_faults.txt"), F_B, GREY),
                  ("with recovery: " + plain_row(fr), F_H, GREEN),
                  (f"failures the robot did not notice: {grab(fr, r'silent.: (\d+ of \d+)')}", F_B, GREY),
                  ("parts made to slip on purpose: " + plain_row("recovery_bench.txt", "recovered"), F_B, GREY),
                  ("parts moved to the wrong compartment: " + plain_row("recovery_bench_misplace.txt", "put right"),
                   F_B, GREY)]), 9)
    explain("Can we trust the simulation?", [
        ("The question", "Simulated friction, weight and bounce are never exactly like the real world."),
        ("What I did", "I repeated the tests with friction, part weight and contact stiffness changed at random "
                       f"in every run. Slipped parts recovered: {counts('recovery_bench_physics.txt')[2]} %; parts "
                       f"in the wrong compartment put right: {counts('recovery_bench_misplace_physics.txt')[2]} %."),
        ("What it means", "The method holds up when the physics changes. It is not a replacement for tests on a "
                          "real robot.")], 12, w)

    hold(w, card([("HumanoidIQ", F_T, WHITE),
                  ("CAD, drawings, calculations, simulation, models and all results:", F_B, GREY),
                  ("github.com/Das2905/HumanoidIQ-Industrial-Autonomous-Robotics", F_H, ACCENT),
                  ("simulation (Sim) and calculation (Calc) only; nothing has been built or measured", F_S, GREY)]), 6)
    w.close()
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
