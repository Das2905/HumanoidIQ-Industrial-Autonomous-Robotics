"""Parametric CAD of the workstation, the components and the custom gripper (build123d), from cad/params.py.

Writes, in millimetres:
  cad/step/<part>.step                     every part, for Fusion 360 or any CAD tool
  cad/step/workstation_assembly.step       conveyor, rack, inspection station and bin placed in the layout
  cad/step/gripper/<part>.step, cad/step/gripper_assembly.step   the gripper (cad/gripper.py)
  cad/mass_properties.json                 gripper masses, centres of mass and inertia tensors from the CAD
  sim/assets/<part>.stl                    meshes for MuJoCo (scaled to metres in sim/scene.py)

Frames: components are centred on their own geometric centre and lie as they do on the belt (gear, bearing and
housing flat, shaft and bolt with their axis along x). Gripper parts use the gripper frame: x along the gripper axis
from the wrist mounting face, y along finger travel, z up when the gripper points forward. Station parts have their
origin at the floor under their centre, z up.

    uv run python cad/build.py
"""
import json, math, os, sys
from build123d import (Box, Cylinder, Polygon, RegularPolygon, Pos, Rot, Compound, Sphere, extrude, chamfer, export_step,
                       export_stl, Align)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from cad import gripper as GR  # noqa: E402

STEP_DIR = os.path.join(HERE, "step")
STL_DIR = os.path.join(ROOT, "sim", "assets")
C = (Align.CENTER, Align.CENTER, Align.CENTER)
MIN = (Align.CENTER, Align.CENTER, Align.MIN)


# ---------------------------------------------------------------- components
involute_gear_profile = GR.involute_gear_profile


def gear():
    g = P.GEAR
    body = extrude(Polygon(*involute_gear_profile(g["module"], g["teeth"], g["pressure_deg"]), align=None), amount=g["width"])
    body = body - Pos(0, 0, -1) * Cylinder(g["bore"] / 2, g["width"] + 2, align=MIN)
    return Pos(0, 0, -g["width"] / 2) * body


def bearing():
    b = P.BEARING; w = b["width"]
    outer = Cylinder(b["od"] / 2, w, align=C) - Cylinder(b["od"] / 2 - 4.5, w + 2, align=C)
    inner = Cylinder(b["id"] / 2 + 4.5, w, align=C) - Cylinder(b["id"] / 2, w + 2, align=C)
    shield = Cylinder(b["od"] / 2 - 4.5, w - 2, align=C) - Cylinder(b["id"] / 2 + 4.5, w, align=C)   # seals, set back 1 mm
    return outer + inner + shield


def shaft():
    s = P.SHAFT
    body = Rot(0, 90, 0) * Cylinder(s["d"] / 2, s["length"], align=C)
    return chamfer(body.edges(), s["chamfer"])                              # both end edges


def bolt():
    b = P.BOLT
    head_r = b["head_af"] / 2 / math.cos(math.radians(30))
    head = Rot(0, 90, 0) * extrude(RegularPolygon(head_r, 6), amount=b["head_h"])
    shank = Pos(b["head_h"], 0, 0) * Rot(0, 90, 0) * Cylinder(b["d"] / 2, b["length"], align=MIN)
    part = head + shank
    return Pos(-(b["head_h"] + b["length"]) / 2, 0, 0) * part


def housing():
    h = P.HOUSING; x, y, z = h["size"]
    body = Box(x, y, z) - Cylinder(h["bore"] / 2, z + 2, align=C)
    for sx in (-1, 1):                                                      # two M6 mounting holes
        body = body - Pos(sx * (x / 2 - 8), 0, 0) * Cylinder(3.3, z + 2, align=C)
    return body


# ---------------------------------------------------------------- defective variants (phase 5 inspection)
def gear_broken_tooth():
    """One tooth broken off, a stub left above the root circle."""
    g = P.GEAR; m, z = g["module"], g["teeth"]
    r_cut = m * (z / 2 - 1.25) + P.DEFECTS["tooth_stub"]                   # tooth k = 0 is centred on the +x axis
    cutter = Pos(r_cut + 5, 0, 0) * Box(10, 6.0, g["width"] + 2)            # 6 mm: the tooth, not its neighbours
    return gear() - cutter


def bearing_open_shield():
    """Top shield missing: the balls and the bottom shield show."""
    b = P.BEARING; w = b["width"]; d = P.DEFECTS
    outer = Cylinder(b["od"] / 2, w, align=C) - Cylinder(b["od"] / 2 - 4.5, w + 2, align=C)
    inner = Cylinder(b["id"] / 2 + 4.5, w, align=C) - Cylinder(b["id"] / 2, w + 2, align=C)
    shield = Pos(0, 0, -w / 2 + 1.5) * (Cylinder(b["od"] / 2 - 4.5, 1.0, align=C) - Cylinder(b["id"] / 2 + 4.5, 2, align=C))
    r_p = (b["od"] + b["id"]) / 4
    balls = [Pos(r_p * math.cos(2 * math.pi * k / d["balls"]), r_p * math.sin(2 * math.pi * k / d["balls"]), 0)
             * Sphere(d["ball_d"] / 2) for k in range(d["balls"])]
    part = outer + inner + shield
    for ball in balls:
        part = part + ball
    return part


def shaft_short():
    s = P.SHAFT
    body = Rot(0, 90, 0) * Cylinder(s["d"] / 2, P.DEFECTS["short_shaft"], align=C)
    return chamfer(body.edges(), s["chamfer"])


def bolt_short():
    b = P.BOLT; L = P.DEFECTS["short_bolt"]
    head_r = b["head_af"] / 2 / math.cos(math.radians(30))
    head = Rot(0, 90, 0) * extrude(RegularPolygon(head_r, 6), amount=b["head_h"])
    shank = Pos(b["head_h"], 0, 0) * Rot(0, 90, 0) * Cylinder(b["d"] / 2, L, align=MIN)
    return Pos(-(b["head_h"] + L) / 2, 0, 0) * (head + shank)


def housing_missing_hole():
    """One of the two M6 mounting holes not drilled."""
    h = P.HOUSING; x, y, z = h["size"]
    body = Box(x, y, z) - Cylinder(h["bore"] / 2, z + 2, align=C)
    return body - Pos(-(x / 2 - 8), 0, 0) * Cylinder(3.3, z + 2, align=C)


DEFECT_PARTS = {"gear_broken_tooth": gear_broken_tooth, "bearing_open_shield": bearing_open_shield,
                "shaft_short": shaft_short, "bolt_short": bolt_short, "housing_missing_hole": housing_missing_hole}


# ---------------------------------------------------------------- stations
def conveyor():
    c = P.CONV; L = c["length"]; W = c["belt_width"]; z_top = P.SURFACE_Z * 1000
    belt = Pos(0, 0, z_top - c["belt_thickness"] / 2) * Box(W, L, c["belt_thickness"])
    rollers = [Pos(0, s * (L / 2 - c["roller_d"] / 2), z_top - c["belt_thickness"] - c["roller_d"] / 2) * Rot(0, 90, 0)
               * Cylinder(c["roller_d"] / 2, W + 10, align=C) for s in (-1, 1)]
    frame_z = z_top - c["belt_thickness"] - c["roller_d"] / 2
    rails = [Pos(s * (W / 2 + 5 + c["frame_w"] / 2), 0, frame_z) * Box(c["frame_w"], L, c["frame_h"]) for s in (-1, 1)]
    guides = [Pos(s * (W / 2 + 5 + 2), 0, z_top + c["side_guide_h"] / 2) * Box(4, L - 60, c["side_guide_h"]) for s in (-1, 1)]
    stop = Pos(0, -L / 2 + 4, z_top + c["end_stop_h"] / 2) * Box(W + 18, 8, c["end_stop_h"])
    legs = [Pos(sx * (W / 2 + 5 + c["frame_w"] / 2), sy * (L / 2 - 60), (frame_z - c["frame_h"] / 2) / 2)
            * Box(c["leg"], c["leg"], frame_z - c["frame_h"] / 2) for sx in (-1, 1) for sy in (-1, 1)]
    motor = (Pos(W / 2 + 5 + c["frame_w"] + c["motor_len"] / 2, L / 2 - c["roller_d"] / 2, frame_z) * Rot(0, 90, 0)
             * Cylinder(c["motor_d"] / 2, c["motor_len"], align=C))
    return Compound(children=[belt, *rollers, *rails, *guides, stop, *legs, motor])


def rack():
    r = P.RACK; cw = r["cell"]; t = r["wall"]
    W = r["cols"] * cw + (r["cols"] + 1) * t; D = r["rows"] * cw + (r["rows"] + 1) * t
    z0 = P.SURFACE_Z * 1000 - r["floor"]
    floor = Pos(0, 0, z0 + r["floor"] / 2) * Box(W, D, r["floor"])
    walls = []
    for i in range(r["cols"] + 1):
        walls.append(Pos(-W / 2 + t / 2 + i * (cw + t), 0, z0 + r["floor"] + r["wall_h"] / 2) * Box(t, D, r["wall_h"]))
    for j in range(r["rows"] + 1):
        walls.append(Pos(0, -D / 2 + t / 2 + j * (cw + t), z0 + r["floor"] + r["wall_h"] / 2) * Box(W, t, r["wall_h"]))
    legs = [Pos(sx * (W / 2 - r["leg_size"] / 2), sy * (D / 2 - r["leg_size"] / 2), z0 / 2) * Box(r["leg_size"], r["leg_size"], z0)
            for sx in (-1, 1) for sy in (-1, 1)]
    return Compound(children=[floor, *walls, *legs])


def inspection():
    s = P.INSPECT; tx, ty = s["top"]; z_top = P.SURFACE_Z * 1000
    top = Pos(0, 0, z_top - s["top_thickness"] / 2) * Box(tx, ty, s["top_thickness"])
    legs = [Pos(sx * (tx / 2 - 20), sy * (ty / 2 - 20), (z_top - s["top_thickness"]) / 2) * Box(30, 30, z_top - s["top_thickness"])
            for sx in (-1, 1) for sy in (-1, 1)]
    post = Pos(-tx / 2 + s["post"] / 2, ty / 2 - s["post"] / 2, z_top + s["post_h"] / 2) * Box(s["post"], s["post"], s["post_h"])
    arm_len = tx / 2 - s["post"] / 2
    arm = Pos(-tx / 2 + s["post"] + arm_len / 2 - s["post"] / 2, ty / 2 - s["post"] / 2, z_top + s["cam_h"] * 1000 + 30) * Box(arm_len, 20, 20)
    arm2 = Pos(0, (ty / 2 - s["post"] / 2) / 2, z_top + s["cam_h"] * 1000 + 30) * Box(20, ty / 2 - s["post"] / 2, 20)
    cam = Pos(0, 0, z_top + s["cam_h"] * 1000 + 10) * Box(90, 25, 25)
    ring = Pos(0, 0, z_top + s["cam_h"] * 1000 - 20) * (Cylinder(s["ring_d"] / 2, 10, align=C) - Cylinder(s["ring_d"] / 2 - 15, 12, align=C))
    return Compound(children=[top, *legs, post, arm, arm2, cam, ring])


def reject_bin():
    b = P.BIN; x, y = b["size"]; h = b["height"]; t = b["wall"]; z0 = b["rim_z"] * 1000 - h
    shell = Pos(0, 0, z0 + h / 2) * Box(x, y, h) - Pos(0, 0, z0 + t + h / 2) * Box(x - 2 * t, y - 2 * t, h)
    stand_h = z0
    stand = [Pos(sx * (x / 2 - 15), sy * (y / 2 - 15), stand_h / 2) * Box(25, 25, stand_h) for sx in (-1, 1) for sy in (-1, 1)]
    return Compound(children=[shell, *stand])


PARTS = {
    "gear": gear, "bearing": bearing, "shaft": shaft, "bolt": bolt, "housing": housing,
    "conveyor": conveyor, "rack": rack, "inspection": inspection, "reject_bin": reject_bin,
}
STATION_POS = {                                                            # mm, in the robot frame
    "conveyor": (P.CONV["centre_x"] * 1000, (P.CONV["start_y"] + P.CONV["end_y"]) / 2 * 1000),
    "rack": (P.RACK["centre"][0] * 1000, P.RACK["centre"][1] * 1000),
    "inspection": (P.INSPECT["centre"][0] * 1000, P.INSPECT["centre"][1] * 1000),
    "reject_bin": (P.BIN["centre"][0] * 1000, P.BIN["centre"][1] * 1000),
}


def gripper_outputs():
    """Gripper: every part as STEP (jaws drawn fully open), the assembly as STEP, the three simulation meshes (static
    group, left jaw group, right jaw group, jaws at pad position 0 so the slide joint sets their position), and the
    mass properties the simulation and the calculations use."""
    os.makedirs(os.path.join(STEP_DIR, "gripper"), exist_ok=True)
    os.makedirs(STL_DIR, exist_ok=True)
    parts = GR.assembly()
    for name, part in parts.items():
        export_step(part, os.path.join(STEP_DIR, "gripper", f"{name}.step"))
    export_step(Compound(children=list(parts.values())), os.path.join(STEP_DIR, "gripper_assembly.step"))
    st = GR.static_parts(); cam = st.pop("camera")                         # the camera gets its own colour
    export_stl(Compound(children=list(st.values())), os.path.join(STL_DIR, "gripper_palm.stl"), tolerance=0.05)
    export_stl(cam, os.path.join(STL_DIR, "wrist_camera.stl"), tolerance=0.05)
    for side, tag in ((1, "left"), (-1, "right")):
        export_stl(Compound(children=list(GR.moving_parts(0.0, side).values())), os.path.join(STL_DIR, f"finger_{tag}.stl"),
                   tolerance=0.05)
    mp = GR.mass_properties(0.0)
    out = {k: {"mass_kg": v[0], "com_m": v[1], "inertia_kgm2": v[3],
               "parts": [{"part": n, "material": mat, "mass_kg": m} for n, mat, m in v[2]]}
           for k, v in mp.items()}
    out["total_kg"] = sum(v[0] for v in mp.values())
    with open(os.path.join(HERE, "mass_properties.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in mp.items():
        print(f"gripper {k:10s} {v[0] * 1000:6.1f} g   centre of mass {[round(c * 1000, 1) for c in v[1]]} mm")
    print(f"gripper total      {out['total_kg'] * 1000:6.1f} g")


def main():
    os.makedirs(STEP_DIR, exist_ok=True); os.makedirs(STL_DIR, exist_ok=True)
    built = {}
    for name, fn in PARTS.items():
        part = fn(); built[name] = part
        export_step(part, os.path.join(STEP_DIR, f"{name}.step"))
        export_stl(part, os.path.join(STL_DIR, f"{name}.stl"), tolerance=0.05 if name in P.COMPONENTS else 0.2)
        bb = part.bounding_box()
        print(f"{name:13s} {bb.size.X:7.1f} x {bb.size.Y:7.1f} x {bb.size.Z:7.1f} mm  volume {part.volume / 1e3:9.1f} cm^3")
    os.makedirs(os.path.join(STEP_DIR, "defects"), exist_ok=True)
    for name, fn in DEFECT_PARTS.items():                                   # meshes for the inspection phase
        part = fn()
        export_step(part, os.path.join(STEP_DIR, "defects", f"{name}.step"))
        export_stl(part, os.path.join(STL_DIR, f"{name}.stl"), tolerance=0.05)
        bb = part.bounding_box()
        print(f"{name:21s} {bb.size.X:6.1f} x {bb.size.Y:6.1f} x {bb.size.Z:6.1f} mm  volume {part.volume / 1e3:7.1f} cm^3")
    assembly = Compound(children=[Pos(x, y, 0) * built[n] for n, (x, y) in STATION_POS.items()])
    export_step(assembly, os.path.join(STEP_DIR, "workstation_assembly.step"))
    gripper_outputs()
    print("wrote cad/step/*.step, cad/step/gripper/*.step, sim/assets/*.stl, cad/mass_properties.json")


if __name__ == "__main__":
    main()
