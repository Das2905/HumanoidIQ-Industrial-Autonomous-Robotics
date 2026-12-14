"""Bill of materials of the gripper: made parts (masses from the CAD), bought parts and fasteners.

    uv run python tools/bom.py        -> docs/bom.csv, docs/bom.md
"""
import csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402

G, R, D, C = P.GRIPPER, P.RAIL, P.DRIVE, P.WRIST_CAM


def cad_mass(mp, part):
    for grp in ("static", "jaw_left"):
        for p in mp[grp]["parts"]:
            if p["part"] == part:
                return p["mass_kg"] * 1000
    return None


def items():
    with open(os.path.join(ROOT, "cad", "mass_properties.json")) as f:
        mp = json.load(f)
    rail_len = G["palm"][1] - 4
    m = lambda n: cad_mass(mp, n)  # noqa: E731
    # item, part number, description, qty, make/buy, material / standard, unit mass g, drawing / note
    return [
        (1, "HIQ-G-001", "Adapter flange", 1, "make", "EN AW-6082 T6", m("flange"), "drawing HIQ-G-001"),
        (2, "HIQ-G-002", "Housing", 1, "make", "EN AW-6082 T6", m("housing"), "drawing HIQ-G-002"),
        (3, "HIQ-G-003", "Cover", 1, "make", "EN AW-6082 T6", m("cover"), "drawing HIQ-G-003"),
        (4, "HIQ-G-004", "Bearing block (L and R mirror)", 2, "make", "EN AW-6082 T6", m("bearing_block_l"),
         "drawing HIQ-G-004; R is the mirror image"),
        (5, "HIQ-G-005", "Lead screw Tr8x1.5 RH/LH", 1, "make", "1.4305", m("lead_screw"), "drawing HIQ-G-005"),
        (6, "HIQ-G-006", "Spur gear m0.5 z34, bore 8.8 (screw)", 1, "make", "POM-C", m("gear_screw"),
         "drawing HIQ-G-006; pressed on the knurled seat"),
        (7, "HIQ-G-007", "Spur gear m0.5 z34, D-bore 3 (motor)", 1, "make", "POM-C", m("gear_motor"),
         "as HIQ-G-006 with Ø3 D-bore"),
        (8, "HIQ-G-008", "Jaw (L and R mirror)", 2, "make", "EN AW-7075 T6", m("jaw"),
         "drawing HIQ-G-008; R is the mirror image"),
        (9, "HIQ-G-009", "Nut slider, RH thread (+y) / LH thread (-y)", 2, "make", "CuSn7Zn4Pb7-C", m("nut_slider"),
         "drawing HIQ-G-009; one RH, one LH"),
        (10, "HIQ-G-010", "Gripper pad 30 x 20 x 2", 2, "make", "NBR 70 Shore A sheet", m("pad"),
         "cut from sheet, bonded with cyanoacrylate"),
        (11, "HIQ-G-011", "Motor plate", 1, "make", "EN AW-6082 T6", m("motor_plate"), "drawing HIQ-G-011"),
        (12, "-", f"Miniature profile rail MGN9, L = {rail_len:.0f} mm, hole pitch 20, E = 5", 1, "buy", "HIWIN MGNR9",
         m("rail"), "cut to length by the supplier"),
        (13, "-", "Carriage MGN9C, standard preload", 2, "buy", "HIWIN MGN9C", R["carriage_mass_kg"] * 1000,
         "ratings from the HIWIN MG catalogue (calc section 6)"),
        (14, "-", "DC motor DCX 16 L, graphite brushes, ball bearings, 18 V, with planetary gearhead GPX 16 A "
         "1-stage 75/19", 1, "buy", "maxon", D["motor_mass_kg"] * 1000,
         "catalogue mass; shaft, face holes and length ASSUMED until the maxon drawing is checked"),
        (15, "-", "Deep-groove ball bearing MR105-2Z (5 x 10 x 4)", 2, "buy", "ISO 15", 1.2, ""),
        (16, "-", "Socket head cap screw M3 x 12 (flange to wrist)", 4, "buy", "ISO 4762 8.8", 1.1,
         "length to suit the wrist thread (interface ASSUMED)"),
        (17, "-", "Socket head cap screw M3 x 8 (housing to flange)", 4, "buy", "ISO 4762 8.8", 0.8, ""),
        (18, "-", "Socket head cap screw M3 x 10 (rail to housing)", 7, "buy", "ISO 4762 8.8", 0.9,
         "with item 19; 0.98 N*m (HIWIN, aluminium base)"),
        (19, "-", "Hexagon nut M3", 7, "buy", "ISO 4032 8", 0.4, "inside the housing"),
        (20, "-", "Socket head cap screw M3 x 8 (jaw to carriage)", 8, "buy", "ISO 4762 8.8", 0.8,
         "2 mm into the 3 mm carriage thread; about 1.1 N*m"),
        (21, "-", "Socket head cap screw M3 x 10 (jaw to nut slider)", 2, "buy", "ISO 4762 8.8", 0.9,
         "tighten after the jaws have run once (self-alignment)"),
        (22, "-", "Socket head cap screw M2.5 x 8 (bearing block to side wall)", 4, "buy", "ISO 4762 8.8", 0.5, ""),
        (23, "-", "Pan head screw M2 x 6 (cover)", 4, "buy", "ISO 14583 A2", 0.3, ""),
        (24, "-", "Socket head cap screw M3 x 10 (motor plate to floor)", 2, "buy", "ISO 4762 8.8", 0.9, ""),
        (25, "-", "Screw M2 x 4 (gearhead to motor plate)", 2, "buy", "ISO 4762 / maxon", 0.2,
         "thread and length to suit the gearhead face (ASSUMED)"),
        (26, "HIQ-G-012", "Camera bracket (L, 3 mm walls)", 1, "make", "EN AW-6082 T6", m("camera_bracket"),
         "drawing HIQ-G-012"),
        (27, "-", "Depth camera Intel RealSense D405 (42 x 42 x 23 mm), USB-C", 1, "buy", "Intel",
         C["mass_kg"] * 1000, "datasheet mass; back thread spacing and depth ASSUMED until the Intel drawing is checked"),
        (28, "-", "Socket head cap screw M3 x 6 (bracket to cover)", 2, "buy", "ISO 4762 8.8", 0.7,
         "into the 3 mm cover, tapped through; 0.5 N*m"),
        (29, "-", "Socket head cap screw M3 x 5 (camera to bracket)", 2, "buy", "ISO 4762 8.8", 0.6,
         "2 mm into the camera's back threads; 0.4 N*m"),
    ]


HEAD = ["item", "part no.", "description", "qty", "make/buy", "material / standard", "unit mass g", "note"]


def main():
    rows = items()
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    with open(os.path.join(ROOT, "docs", "bom.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEAD)
        for r in rows:
            w.writerow(list(r[:6]) + [f"{r[6]:.1f}"] + [r[7]])
    total = sum(r[3] * r[6] for r in rows)
    with open(os.path.join(ROOT, "docs", "bom.md"), "w") as f:
        f.write("# Gripper bill of materials\n\nGenerated by `tools/bom.py` from the CAD (`cad/gripper.py`). Masses of made "
                "parts are from the CAD solids and material densities; bought parts use catalogue or ASSUMED values.\n\n")
        f.write("| " + " | ".join(HEAD) + " |\n|" + "---|" * len(HEAD) + "\n")
        for r in rows:
            f.write("| " + " | ".join([str(r[0]), r[1], r[2], str(r[3]), r[4], r[5], f"{r[6]:.1f}", r[7]]) + " |\n")
        f.write(f"\nTotal mass including fasteners: **{total:.0f} g** (CAD parts only: see cad/mass_properties.json).\n")
    print(f"{len(rows)} items, {sum(r[3] for r in rows)} pieces, {total:.0f} g")


if __name__ == "__main__":
    main()
