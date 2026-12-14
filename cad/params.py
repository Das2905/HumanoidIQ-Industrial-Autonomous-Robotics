"""Every dimension of the workstation, the gripper and the components, in one place (millimetres unless stated).

The CAD (cad/build.py), the MuJoCo scene (sim/scene.py), the drawings and the engineering calculations
(tools/calc.py) all read these numbers, so a change here changes all of them.

Layout (robot frame: x forward, y left, z up, origin on the floor under the pelvis; metres) comes from the
reachability analysis (tools/reachability.py, results/reachability.txt): with the legs fixed, the G1's right
gripper reaches top-down best at 0.80-0.90 m height and up to ~0.5 m from the body axis, so every work surface is at
0.78 m and every pick or place point lies 0.26-0.51 m from the body axis (top-down reach at a TCP height of
0.80 m ends at 0.54 m with the 0.14 m gripper).
"""

# ---------------- materials (kg/m^3) ----------------
STEEL = 7850.0
ALUMINIUM = 2700.0
RUBBER_MU = 0.8            # gripper pad on steel/aluminium, dry (typical 0.6-1.0; Calc uses 0.6 as the low end)

# ---------------- work surfaces ----------------
SURFACE_Z = 0.78           # m, top of conveyor belt, rack floor, inspection table, bin rim reference

# ---------------- conveyor (belt runs along -y, from the robot's left to its front) ----------------
CONV = dict(
    length=900.0, belt_width=180.0, belt_thickness=6.0, roller_d=50.0, frame_h=40.0, frame_w=30.0, leg=40.0,
    side_guide_h=25.0, end_stop_h=30.0,
    centre_x=0.36, start_y=0.75, end_y=-0.12,   # m: belt centre line and its two ends (the end stop is at end_y)
    speed=0.08,                                 # m/s belt speed
    motor_power_w=10.0,                         # gearmotor class chosen by tools/calc.py (needs < 1 W at the roller)
    motor_d=50.0, motor_len=70.0,
)

# ---------------- storage rack: open-top compartment rack, 3 x 2, on the robot's right front ----------------
RACK = dict(
    cols=3, rows=2, cell=110.0, wall=6.0, wall_h=45.0, floor=8.0,
    centre=(0.24, -0.30),                       # m (farthest slot 0.51 m from the body axis)
    legs=4, leg_size=30.0,
)

# ---------------- inspection station: table, camera post and ring light, on the robot's left front ----------------
INSPECT = dict(
    top=(240.0, 200.0), top_thickness=20.0, centre=(0.08, 0.42),   # m centre (clear of the conveyor frame at x > 0.235)
    post_h=360.0, post=30.0, cam_h=0.32,                            # camera 0.32 m above the table top
    ring_d=120.0,
)

# ---------------- rejection bin, on the robot's right side ----------------
BIN = dict(size=(200.0, 160.0), height=120.0, wall=4.0, centre=(-0.10, -0.40), rim_z=0.78)

# ---------------- components (steel unless stated) ----------------
GEAR = dict(module=2.0, teeth=20, width=15.0, bore=10.0, pressure_deg=20.0)          # spur gear, OD 44 mm
BEARING = dict(od=47.0, id=20.0, width=14.0)                                         # 6204-size deep-groove ball bearing
SHAFT = dict(d=16.0, length=90.0, chamfer=1.0)
BOLT = dict(d=10.0, length=50.0, head_af=16.0, head_h=6.4)                           # M10 x 50 hex bolt (ISO 4017 head)
HOUSING = dict(size=(60.0, 45.0, 35.0), bore=30.0, material="aluminium")             # bearing housing block
COMPONENTS = ["gear", "bearing", "shaft", "bolt", "housing"]
RACK_SLOT = {"gear": (0, 0), "bearing": (2, 1), "shaft": (1, 0), "bolt": (1, 1), "housing": (2, 0)}   # (col, row)
# ---------------- defects (phase 5): what the inspection must find; each part type has one shape defect, all can corrode
DEFECTS = dict(
    types={"gear": ["broken_tooth", "corrosion"], "bearing": ["open_shield", "corrosion"], "shaft": ["short", "corrosion"],
           "bolt": ["short", "corrosion"], "housing": ["missing_hole", "corrosion"]},
    short_shaft=80.0,           # mm instead of 90 (wrong cut length)
    short_bolt=40.0,            # mm shank: an M10 x 40 mixed in with the M10 x 50
    tooth_stub=1.0,             # mm of the broken tooth left above the root circle
    ball_d=7.938, balls=8,      # 6204 rolling elements, visible when the top shield is missing
    corrosion_d=(4.0, 10.0),    # mm, diameter range of a corrosion patch; 1-3 patches on the top
    rate=0.2,                   # fraction of defective parts in the trials (a test mix, ASSUMED, not a process figure)
)
SPARE_SLOT = (0, 1)        # overflow cell; it is the one nearest the body, where the arm has the least wrist freedom

# ---------------- custom two-finger parallel gripper on the G1's right wrist ----------------
# Gripper frame: x along the gripper axis from the wrist mounting face, y along finger travel, z completes the frame.
# Stack along x: flange 0-8 | housing 8-45 (gearmotor, gear pair, lead screw, nut sliders inside) | MGN9 rail on the
# housing front face 45-51.5, MGN9C carriages up to 55 | jaws (aluminium, base + finger in one piece) from 55, pads at
# the fingertips. Each jaw is pushed by a bronze nut slider whose tongue passes through a slot in the housing front
# wall, above the rail.
# Drive: maxon DCX 16 L + GPX 16 (Ø16) gearmotor -> spur gear pair 1:1 -> Tr8x1.5 lead screw, right-hand thread on +y, left-hand on -y, so
# one screw moves both jaws symmetrically; the thread is self-locking (the grip holds without power).
GRIPPER = dict(
    flange_d=46.0, flange_t=8.0,                # adapter flange (replaces Unitree's rubber hand)
    flange_pcd=36.0, flange_bolt_d=3.4,         # 4 x M3 on PCD 36 (ASSUMED wrist interface; not from a Unitree drawing)
    flange_bore=14.0,                           # cable pass-through
    housing_len=37.0, wall=3.0,                 # aluminium housing behind the rail (x 8-45)
    palm=(47.0, 134.0, 56.0),                   # envelope from flange face to jaw face: length (x 8-55), width, height
    finger_len=60.0, finger_t=8.0, finger_w=22.0,
    pad_t=2.0, pad_len=30.0,                    # NBR pad (70 Shore A) on each finger's inner face, at the fingertip
    max_opening=60.0,                           # mm between the pads, fully open (largest part: 47 mm bearing)
    min_opening=6.0,                            # mm, closed stop (the nut sliders meet the gear on the screw centre)
    max_force_n=40.0,                           # N per finger, set by the motor current limit
    finger_speed=60.0,                          # mm/s per finger
)
RAIL = dict(                                    # MGN9 rail, two MGN9C carriages: HIWIN MG series catalogue (2025)
    rail_w=9.0, rail_h=6.5, carriage_w=20.0, carriage_l=28.9, height=10.0,   # height: rail base to carriage top
    hole_b=15.0, hole_c=10.0, hole_thread="M3", thread_depth=3.0,          # carriage holes M3 x 3 deep
    mass_kg_per_m=0.38, carriage_mass_kg=0.016,
    C_kn=1.86, C0_kn=2.55, MP_nm=7.35, MY_nm=7.35, MR_nm=11.76,             # dynamic/static load, static moments
    rail_pitch=20.0, rail_e_std=7.5,                                        # hole pitch P; HIWIN: keep E <= P/2
    block_torque_nm=1.86, rail_torque_al_nm=0.98,                           # M3 into the block; rail M3 on aluminium
    jaw_offset=5.0,                              # carriage starts 5 mm outboard of the pad face, so the heads of the
)                                                # inner M3 screws clear the finger and its root fillet
DRIVE = dict(
    screw="Tr8x1.5 RH/LH", screw_d=8.0, screw_d2=7.25, screw_d3=6.2, lead=1.5, flank_deg=30.0,   # ISO 2904
    screw_x=36.0, screw_z=15.0, screw_len=90.0,  # screw axis (inside the housing) and threaded length
    journal_d=5.0, bearing="MR105-2Z (5x10x4)",
    nut_len=10.0, nut_material="CuSn7 bronze",
    mu_screw=0.15,                              # steel on bronze, greased (0.1-0.2)
    gear_module=0.5, gear_teeth=34, gear_width=5.0,   # 1:1 pair, centre distance 17 mm, POM-C
    motor_d=16.0, motor_len=54.0, motor_x=19.0,  # envelope: the longest gearmotor that fits (ASSUMED until the maxon
    motor_mass_kg=0.062,                         # configurator drawing is checked); mass 42 g + 20 g, catalogue
    # maxon DCX 16 L, graphite brushes, ball bearings, 18 V winding (catalogue page 108, 2025/26)
    motor="maxon DCX 16 L GB KL 18V", motor_un=18.0, motor_n0=12800.0, motor_stall_mnm=74.5, motor_i0=0.034,
    motor_r=3.22, motor_kt=13.3, motor_grad=173.0, motor_in=0.906, motor_rth2=7.21, motor_tau_w=19.7,
    # maxon GPX 16 A, 1 stage, 75/19 = 3.9:1 (catalogue page 381, 2025/26)
    gh="maxon GPX 16 A 3.9:1", gh_i=75 / 19, gh_eta=0.90, gh_t_cont=0.20, gh_t_int=0.25, gh_p_cont=6.5,
    gh_n_in_max=12000.0, gh_radial_n=30.0, gh_radial_at=5.0, gh_len=15.8,
    supply_v=15.0,                               # driver supply: sets stall torque and no-load speed (calc section 4)
    clamp_time_s=1.0,                            # motor current on at each grip; then off, the screw self-locks (ASSUMED)
    eta_gear=0.95,
)


# Wrist camera: Intel RealSense D405 on an L-bracket on top of the cover, looking along the gripper axis past the
# fingertips. Datasheet (Intel RealSense D400 Series, D405 mechanical dimensions): 42 x 42 x 23 mm, 58 g, two M3
# mounting threads on the back face, depth start point 3.7 mm behind the front glass, ideal range 70-500 mm,
# depth FOV 87 x 58 deg.
WRIST_CAM = dict(
    model="Intel RealSense D405", width=42.0, height=42.0, depth=23.0, mass_kg=0.058,
    glass_to_origin=3.7,                        # mm, depth origin behind the front glass (datasheet 4.8)
    min_range=70.0, max_range=500.0, fovy=58.0,
    back_m3=(25.0, 0.0),                        # ASSUMED: 2 x M3 on the back, 25 mm apart across, at mid-height
    m3_depth=3.0,                               # ASSUMED usable thread depth in the camera housing
    bracket_t=3.0,                              # EN AW-6082 T6 plate
    bracket_x=(14.0, 44.0),                     # base plate on the cover, x range (cover: x 8-45)
    bracket_screws=[(20.0, 12.0), (20.0, -12.0)],   # (x, y) 2 x M3 into the 3 mm cover, tapped through
)


def wrist_cam_box_mm():
    """D405 body in the gripper frame (mm): x0, x1, y0, y1, z0, z1. Front glass flush with the jaw face, sitting on
    the bracket base plate on top of the cover; the back face against the bracket's upright."""
    c, g = WRIST_CAM, GRIPPER
    x1 = jaw_face_x(); z0 = g["palm"][2] / 2 + c["bracket_t"]
    return x1 - c["depth"], x1, -c["width"] / 2, c["width"] / 2, z0, z0 + c["height"]


def wrist_cam_pos_m():
    """Optical origin of the wrist camera in the gripper frame (m): centre of the front face, 3.7 mm behind the
    glass (the stereo pair is modelled as one camera at the face centre)."""
    x0, x1, y0, y1, z0, z1 = wrist_cam_box_mm()
    return ((x1 - WRIST_CAM["glass_to_origin"]) / 1000.0, 0.0, (z0 + z1) / 2000.0)


def jaw_face_x():
    """x of the carriage tops, where the jaws sit (finger roots), mm."""
    return GRIPPER["flange_t"] + GRIPPER["housing_len"] + RAIL["height"]


def tcp_offset_m():
    """Tool centre point (middle of the pads) from the gripper's mounting face, along the gripper axis, metres."""
    g = GRIPPER
    return (jaw_face_x() + g["finger_len"] - g["pad_len"] / 2) / 1000.0


# ---------------- derived positions (metres, robot frame) ----------------
def rack_size_mm():
    r = RACK
    return (r["cols"] * r["cell"] + (r["cols"] + 1) * r["wall"], r["rows"] * r["cell"] + (r["rows"] + 1) * r["wall"])


def rack_slot_xy(col, row):
    """Centre of a rack compartment (cols along x, rows along y)."""
    r = RACK; W, D = rack_size_mm(); pitch = r["cell"] + r["wall"]
    x = r["centre"][0] * 1000 - W / 2 + r["wall"] + r["cell"] / 2 + col * pitch
    y = r["centre"][1] * 1000 - D / 2 + r["wall"] + r["cell"] / 2 + row * pitch
    return x / 1000.0, y / 1000.0


def conveyor_centre_y():
    return (CONV["start_y"] + CONV["end_y"]) / 2


# Each part lying on a surface: rest height of its centre above the surface, and the grasp in the part frame
# (point between the pads, and the axis the fingers close along). Metres.
def part_geometry():
    hex_r = BOLT["head_af"] / 2 / 1000.0
    return {
        "gear":    dict(half_h=GEAR["width"] / 2000, grasp=(0.0, 0.0, 0.0), axis="any",
                        width=(GEAR["module"] * (GEAR["teeth"] + 2)) / 1000),
        "bearing": dict(half_h=BEARING["width"] / 2000, grasp=(0.0, 0.0, 0.0), axis="any", width=BEARING["od"] / 1000),
        "shaft":   dict(half_h=SHAFT["d"] / 2000, grasp=(0.0, 0.0, 0.0), axis="y", width=SHAFT["d"] / 1000),
        "bolt":    dict(half_h=hex_r, grasp=(-0.002, 0.0, 0.0), axis="y", width=BOLT["d"] / 1000),
        "housing": dict(half_h=HOUSING["size"][2] / 2000, grasp=(0.0, 0.0, 0.0), axis="y", width=HOUSING["size"][1] / 1000),
    }
