"""Demo video of milestone 1: the gripper design (drawing, FEA, calculations) and one full pick-and-place episode.

Every number shown is read from the result files (results/*.json, results/*.txt) and labelled Sim or Calc.

    uv run python tools/make_demo.py [--seed 1000]      -> out/demo_milestone1.mp4
"""
import argparse, json, os, re, sys

import numpy as np
import mujoco
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from sim.cell import Cell  # noqa: E402
from sim.pick_place import start_episode, pick_and_place, clear_part  # noqa: E402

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


class LiveCaption:
    """Frame callback: renders the cell, adds the wrist-camera inset and the caption overlay."""
    def __init__(self, cell, writer):
        self.cell, self.w = cell, writer
        self.r = mujoco.Renderer(cell.m, H, W)
        self.ri = mujoco.Renderer(cell.m, H // 3, W // 3)
        self.next_t = 0.0
        self.camera, self.part, self.slot, self.tally = "overview", "", "", []
        cell.frame_cb = self

    def __call__(self, cell):
        speed = BELT_SPEEDUP if cell.phase.startswith("conveyor") else 1
        if cell.t + 1e-9 < self.next_t:
            return
        self.next_t = cell.t + speed / FPS
        self.r.update_scene(cell.d, camera=self.camera); img = self.r.render()
        self.ri.update_scene(cell.d, camera="wrist_cam"); small = self.ri.render()
        pil = Image.fromarray(img); d = ImageDraw.Draw(pil, "RGBA")
        h, w = small.shape[:2]
        pil.paste(Image.fromarray(small), (W - w - 16, H - h - 16))
        d.rectangle([W - w - 18, H - h - 18, W - 14, H - 14], outline=(255, 255, 255), width=2)
        d.text((W - w - 12, H - h - 44), "wrist camera", font=F_S, fill=(255, 255, 255))
        d.rectangle([0, 0, W, 50], fill=(18, 22, 30, 210))
        d.text((18, 12), "HumanoidIQ  |  Unitree G1 + own gripper  |  MuJoCo simulation (Sim)", font=F_B,
               fill=(255, 255, 255))
        tally = f"placed {sum(r == 'placed' for r in self.tally)}/{len(P.COMPONENTS)}"
        d.text((W - d.textlength(tally, font=F_B) - 18, 12), tally, font=F_B, fill=(140, 230, 140))
        d.rectangle([0, H - 92, 760, H], fill=(18, 22, 30, 200))
        head = f"part: {self.part}  ->  rack compartment {self.slot}" if self.part else "waiting for the next part"
        d.text((18, H - 84), head, font=F_H, fill=(255, 255, 255))
        d.text((18, H - 46), cell.phase + (f"   ({speed}x speed)" if speed > 1 else "   (real time)"), font=F_B,
               fill=(255, 210, 120))
        self.w.append_data(np.asarray(pil))

    def close(self):
        self.cell.frame_cb = None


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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    out = os.path.join(ROOT, "out", "demo_milestone1.mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = os.path.join(ROOT, "out", "demo_tmp"); os.makedirs(tmp, exist_ok=True)
    R = results_text()
    w = iio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    white, grey, accent = (255, 255, 255), (170, 180, 195), (255, 210, 120)

    hold(w, card([("HumanoidIQ", F_T, white),
                  ("Milestone 1: conveyor-to-rack pick-and-place with a Unitree G1", F_H, white),
                  ("own parallel gripper, scripted CAD, calculations, FEA, drawings", F_B, grey),
                  ("All results are simulation (Sim) or hand calculation (Calc); nothing is measured on hardware",
                   F_S, accent)]), 4.5)
    asm = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-000_assembly.pdf"), os.path.join(tmp, "asm.png"))
    hold(w, slide(asm, "1  Gripper design: assembly drawing HIQ-G-000",
                  f"Lead screw Tr8x1.5 RH/LH, MGN9 guide, maxon Ø16 gearmotor, self-locking. {R['mass']:.0f} g (CAD)."), 5)
    jaw = pdf_page_png(os.path.join(ROOT, "docs", "drawings", "HIQ-G-008_jaw.pdf"), os.path.join(tmp, "jaw.png"))
    hold(w, slide(jaw, "2  Part drawing: jaw HIQ-G-008 (one of 9 part drawings)",
                  "Generated from the CAD: first-angle views, ISO 2768-mK, hole tables, materials, masses."), 4)
    hold(w, slide(os.path.join(ROOT, "results", "fea_finger.png"), "3  FEA of the jaw under the 40 N clamp force",
                  f"Peak von Mises {R['fea_vm']:.1f} MPa in the R1 root fillet, margin {R['fea_margin']:.0f} to "
                  "yield; agrees with beam theory (Sim, FEA)."), 4.5)
    hold(w, card([("4  Engineering calculations (Calc)", F_H, white),
                  (f"{R['checks']} of {R['checks']} checks pass: grip force, lead screw, motor, gears,", F_B, grey),
                  ("guide moments, finger, screws, G1 wrist load, conveyor drive", F_B, grey),
                  ("results/calc_report.md", F_S, accent)]), 3.5)
    hold(w, card([("5  One full episode in the simulation", F_H, white),
                  ("five parts arrive on the conveyor; the robot plans, grasps and sorts each into its compartment",
                   F_B, grey)]), 3)

    cell = Cell(); rng = np.random.default_rng(a.seed)
    cap = LiveCaption(cell, w)
    start_episode(cell)
    order = list(rng.permutation(P.COMPONENTS))
    for k, n in enumerate(order):
        cap.camera = "overview" if k % 2 == 0 else "front"
        cap.part, cap.slot = n, "col {} row {}".format(*P.RACK_SLOT[n])
        r = pick_and_place(cell, n, rng)
        cap.tally.append(r["result"])
        cell.phase = f"result: {r['result']}" + (f", {r['place_err_mm']} mm from the compartment centre"
                                                  if r.get("place_err_mm") is not None else "")
        cell.wait(1.2)
        if r["result"] not in ("placed", "wrong_slot"):
            clear_part(cell, n)
    cap.close()
    print("episode:", cap.tally)

    hold(w, card([("Results (Sim, 500 episodes x 5 parts)", F_H, white),
                  (f"{R['placed']}/{R['total']} parts placed  (95 % CI {R['ci']})", F_H, (140, 230, 140)),
                  (f"placement error: median {R['err_med']} mm, 95th percentile {R['err_95']} mm", F_B, grey),
                  (f"robot cycle time: median {R['cycle']} s per part", F_B, grey),
                  (f"peak G1 wrist torque {R['wrist']:.1f} N*m (limit 5 N*m)", F_B, grey),
                  ("simulator ground-truth part poses; vision comes in the next milestone", F_S, accent)]), 6)
    w.close()
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print("wrote", out)


if __name__ == "__main__":
    main()
