"""The custom two-finger parallel gripper, part by part (build123d), from cad/params.py.

Every part is modelled in the gripper frame (mm): x along the gripper axis from the wrist mounting face, y along
finger travel, z up when the gripper points forward. Moving parts are built for one jaw position q: the distance of
that jaw's pad face from the centre plane (q = opening / 2); side +1 is the left jaw (+y), -1 the right jaw.

Static group (one body in the simulation): flange, housing, cover, bearing blocks, lead screw, gears, gearmotor, rail,
wrist camera (Intel RealSense D405) and its bracket.
Moving group per side: carriage, jaw, nut slider, pad.
"""
import math
from build123d import Box, Cylinder, Polygon, Pos, Rot, Plane, extrude, fillet, mirror, Align

from cad import params as P

G, R, D = P.GRIPPER, P.RAIL, P.DRIVE
C = (Align.CENTER, Align.CENTER, Align.CENTER)
MIN = (Align.CENTER, Align.CENTER, Align.MIN)
X0_HOUSING = G["flange_t"]
X1_HOUSING = G["flange_t"] + G["housing_len"]
X_JAW = P.jaw_face_x()
HALF_W = G["palm"][1] / 2
Z_TOP = G["palm"][2] / 2 - G["wall"]                   # housing body top (the cover sits on it)
Z_BOT = -G["palm"][2] / 2

# materials: density kg/m^3, and whether the part is bought (mass from the catalogue/assumption, not the CAD volume)
MATERIAL = {
    "flange": ("EN AW-6082 T6", 2700), "motor_plate": ("EN AW-6082 T6", 2700), "housing": ("EN AW-6082 T6", 2700), "cover": ("EN AW-6082 T6", 2700),
    "bearing_block": ("EN AW-6082 T6", 2700), "lead_screw": ("1.4305 stainless steel", 7900),
    "gear": ("POM-C", 1410), "rail": ("steel (MGN9, bought)", 7850), "carriage": ("steel (MGN9C, bought)", 7850),
    "jaw": ("EN AW-7075 T6", 2810), "nut_slider": ("CuSn7 bronze", 8800), "pad": ("NBR 70 Shore A", 1200),
    "gearmotor": ("bought, maxon DCX 16 L + GPX 16 3.9:1", None),
    "camera_bracket": ("EN AW-6082 T6", 2700), "camera": ("bought, Intel RealSense D405", None),
}
BOUGHT_MASS_KG = {"camera": P.WRIST_CAM["mass_kg"], "gearmotor": D["motor_mass_kg"], "carriage": R["carriage_mass_kg"],    # MGN9C: HIWIN catalogue
                  "rail": R["mass_kg_per_m"] * (2 * HALF_W - 4) / 1000}              # MGN9 rail (catalogue nominal)


def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def cyl_x(r, x0, x1, y=0.0, z=0.0):
    return Pos(x0, y, z) * Rot(0, 90, 0) * Cylinder(r, x1 - x0, align=MIN)


def cyl_y(r, y0, y1, x=0.0, z=0.0):
    return Pos(x, y0, z) * Rot(-90, 0, 0) * Cylinder(r, y1 - y0, align=MIN)


def involute_gear_profile(module, teeth, pressure_deg=20.0, n_inv=8):
    """Spur gear outline: standard involute teeth, addendum 1 m, dedendum 1.25 m (points in the xy plane)."""
    rp = module * teeth / 2; rb = rp * math.cos(math.radians(pressure_deg))
    ra = rp + module; rf = max(rp - 1.25 * module, 0.5 * rb)
    inv = lambda a: math.tan(a) - a                                         # noqa: E731
    half_tooth = math.pi / (2 * teeth) + inv(math.acos(rb / rp))
    pts = []
    for k in range(teeth):
        c = 2 * math.pi * k / teeth
        flank = [(rf, half_tooth)]
        for i in range(n_inv + 1):
            r = rb + (ra - rb) * i / n_inv
            flank.append((r, half_tooth - inv(math.acos(min(rb / r, 1.0)))))
        pts += [(r * math.cos(c - th), r * math.sin(c - th)) for r, th in flank]
        pts += [(r * math.cos(c + th), r * math.sin(c + th)) for r, th in reversed(flank)]
    return pts


# ------------------------------------------------------------------ static parts
def flange():
    part = cyl_x(G["flange_d"] / 2, 0, G["flange_t"]) - cyl_x(G["flange_bore"] / 2, -1, G["flange_t"] + 1)
    r = G["flange_pcd"] / 2
    for k in range(4):                                                      # 4 x M3 clearance to the wrist (assumed)
        a = math.radians(45 + 90 * k)
        part -= cyl_x(G["flange_bolt_d"] / 2, -1, G["flange_t"] + 1, r * math.cos(a), r * math.sin(a))
    for y, z in HOUSING_SCREWS:                                             # 4 x M3 tapped, housing screwed on from inside
        part -= cyl_x(1.25, G["flange_t"] - 6, G["flange_t"] + 1, y, z)
    return part


# housing-to-flange screws (y, z), PCD 26; the position at +z is left out because the motor gear sits there
HOUSING_SCREWS = [(13.0, 0.0), (-13.0, 0.0), (0.0, -13.0), (-9.19, 9.19)]
RAIL_HOLES = [-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0]                  # pitch 20; E = 5 on the 130 mm rail (HIWIN: E <= P/2)
COVER_HOLES = [(9.5, 65.5), (9.5, -65.5), (43.5, 65.5), (43.5, -65.5)]      # (x, y) in the housing corners
BLOCK_HOLES = [(30.0, 8.5), (30.0, 21.5)]                                    # (x, z): bearing block to side wall
BLOCK_X0 = 27.5                                                             # bearing block inner face (motor clear)
PLATE_Y = (3.0, 9.0)                                                        # motor plate between gear pair and motor
PLATE_X = (11.0, 28.5)
PLATE_FLOOR_HOLES = [15.0, 24.5]                                            # x of 2 x M3 from below, at y = 6
MOTOR_SCREWS = [(-6.0, 0.0), (6.0, 0.0)]                                    # (dx, dz): 2 x M2 on PCD 12, ASSUMED


def housing():
    w = G["wall"]
    body = box(X0_HOUSING, X1_HOUSING, -HALF_W, HALF_W, Z_BOT, Z_TOP)
    body -= box(X0_HOUSING + w, X1_HOUSING - w, -HALF_W + w, HALF_W - w, Z_BOT + w, Z_TOP + 1)   # open top
    body -= box(X1_HOUSING - w - 1, X1_HOUSING + 1, -42, 42, 11, 21)          # slot for the nut-slider tongues
    tip = D["gear_module"] * (D["gear_teeth"] + 2) / 2 + 0.5                # gear tip radius + 0.5 clearance
    gy = D["gear_width"] / 2 + 1.0
    body -= box(X1_HOUSING - w - 1, X1_HOUSING + 1, -gy, gy, D["screw_z"] - tip, Z_TOP + 1)        # screw gear notch
    body -= box(D["motor_x"] - tip, X0_HOUSING + w + 1, -gy, gy, D["screw_z"] - tip, Z_TOP + 1)    # motor gear pocket
    body -= cyl_x(G["flange_bore"] / 2, X0_HOUSING - 1, X0_HOUSING + w + 1)  # cable pass-through
    for y, z in HOUSING_SCREWS:                                             # M3 clearance to the flange
        body -= cyl_x(1.7, X0_HOUSING - 1, X0_HOUSING + w + 1, y, z)
    for y in RAIL_HOLES:                                                    # M3 through, nuts inside
        body -= cyl_x(1.7, X1_HOUSING - w - 1, X1_HOUSING + 1, y, 0.0)
    for x, y in COVER_HOLES:                                                # M2 tapped, 6 deep
        body -= Pos(x, y, Z_TOP - 6) * Cylinder(0.8, 7, align=MIN)
    for xx in PLATE_FLOOR_HOLES:                                            # M3 clearance to the motor plate
        body -= Pos(xx, sum(PLATE_Y) / 2, Z_BOT - 1) * Cylinder(1.7, w + 2, align=MIN)
    for x, z in BLOCK_HOLES:                                                # M2.5 clearance to the bearing blocks
        for sgn in (1, -1):
            body -= cyl_y(1.45, sgn * HALF_W - 2 * w if sgn > 0 else -HALF_W - 1, sgn * HALF_W + 1 if sgn > 0 else -HALF_W + 2 * w, x, z)
    return body


def cover():
    c = box(X0_HOUSING, X1_HOUSING, -HALF_W, HALF_W, Z_TOP, G["palm"][2] / 2)
    for x, y in COVER_HOLES:
        c -= Pos(x, y, Z_TOP - 1) * Cylinder(1.2, 5, align=MIN)
    for x, y in P.WRIST_CAM["bracket_screws"]:                              # M3 tapped through, camera bracket
        c -= Pos(x, y, Z_TOP - 1) * Cylinder(1.25, 5, align=MIN)
    return c


# ------------------------------------------------------------------ wrist camera and its bracket
CAM = P.WRIST_CAM


def camera():
    """Intel RealSense D405, simplified: the 42 x 42 x 23 mm body with rounded edges, the two lens windows of the
    18 mm stereo pair on the front face, and the two M3 threads on the back (bought part, catalogue mass)."""
    x0, x1, y0, y1, z0, z1 = P.wrist_cam_box_mm()
    body = box(x0, x1, y0, y1, z0, z1)
    body = fillet([e for e in body.edges() if abs((e.end_point() - e.start_point()).X) > 1], 3.0)
    zc = (z0 + z1) / 2
    for y in (9.0, -9.0):                                                   # lens windows, 0.5 mm recessed
        body -= cyl_x(3.0, x1 - 0.5, x1 + 1, y, zc)
    for dy in (CAM["back_m3"][0] / 2, -CAM["back_m3"][0] / 2):
        body -= cyl_x(1.25, x0 - 1, x0 + CAM["m3_depth"], dy, zc + CAM["back_m3"][1])
    return body


def camera_bracket():
    """L-bracket, machined from EN AW-6082 T6 (3 mm walls): base plate on the cover (2 x M3 into the cover), upright behind the camera
    (2 x M3 into the camera's back threads). The camera rests on the base plate."""
    x0, x1, y0, y1, z0, z1 = P.wrist_cam_box_mm()
    t = CAM["bracket_t"]; zb = G["palm"][2] / 2
    base = box(CAM["bracket_x"][0], CAM["bracket_x"][1], y0, y1, zb, zb + t)
    upright = box(x0 - t, x0, y0, y1, zb + t, z1 - 6)
    br = base + upright                                                     # machined: sharp inside corner,
                                                                            # so the camera sits flush in it
    for x, y in CAM["bracket_screws"]:
        br -= Pos(x, y, zb - 1) * Cylinder(1.7, t + 2, align=MIN)
    zc = (z0 + z1) / 2
    for dy in (CAM["back_m3"][0] / 2, -CAM["back_m3"][0] / 2):
        br -= cyl_x(1.7, x0 - t - 1, x0 + 1, dy, zc + CAM["back_m3"][1])
    return br


def bearing_block(side):
    """Carries one MR105-2Z (Ø10 seat, 4 deep, from the inner end; the bearing sits against the thread shoulder of the
    screw, so the two bearings locate the screw axially). Fixed by 2 x M2.5 through the housing side wall."""
    sx, sz = D["screw_x"], D["screw_z"]
    y0, y1 = 45.0, HALF_W - G["wall"]
    blk = box(BLOCK_X0, X1_HOUSING - G["wall"], y0, y1, 6.0, Z_TOP)
    blk -= cyl_y(5.0, y0 - 1, y0 + 4, sx, sz) + cyl_y(3.0, y0, y1 + 1, sx, sz)
    for x, z in BLOCK_HOLES:
        blk -= cyl_y(1.025, y1 - 8, y1 + 1, x, z)                            # M2.5 tapped
    return blk if side > 0 else mirror(blk, Plane.XZ)


def d_profile(r, flat, y0, y1, x, z):
    """Cylinder along y of radius r with a flat at distance `flat` from the axis on the +z side (a D-shaft or D-bore)."""
    return cyl_y(r, y0, y1, x, z) - box(x - r - 1, x + r + 1, y0 - 1, y1 + 1, z + flat, z + r + 1)


SEAT = D["gear_width"] / 2 + 0.1                                            # half length of the gear seat
GEAR_SEAT_D, GEAR_BORE_D = 9.0, 8.8                                         # knurled seat, gear bore (press fit)


def lead_screw():
    """Tr8x1.5 RH on +y, LH on -y (thread shown as its major diameter), Ø9 knurled gear seat in the middle (the POM gear,
    bore Ø8.8, slides over the Ø8 thread and is pressed onto the knurl), Ø5 journals for the MR105 bearings."""
    sx, sz = D["screw_x"], D["screw_z"]; L = D["screw_len"]
    s = cyl_y(D["screw_d"] / 2, SEAT, L / 2, sx, sz) + cyl_y(D["screw_d"] / 2, -L / 2, -SEAT, sx, sz)
    s += cyl_y(GEAR_SEAT_D / 2, -SEAT, SEAT, sx, sz)
    s += cyl_y(D["journal_d"] / 2, L / 2, L / 2 + 8, sx, sz) + cyl_y(D["journal_d"] / 2, -L / 2 - 8, -L / 2, sx, sz)
    return s


def gear(x):
    """m0.5 z34 spur gear, POM-C. Screw gear: Ø8.8 bore pressed onto the knurled Ø9 seat; motor gear: Ø3 D-bore."""
    m, z, b = D["gear_module"], D["gear_teeth"], D["gear_width"]
    prof = Polygon(*involute_gear_profile(m, z), align=None)
    g = Pos(x, -b / 2, D["screw_z"]) * Rot(-90, 0, 0) * extrude(prof, amount=b)
    if x != D["screw_x"]:                                                   # half a tooth pitch: teeth mesh in gaps
        g = Pos(x, 0, D["screw_z"]) * Rot(0, 180 / z, 0) * Pos(-x, 0, -D["screw_z"]) * g
    if x == D["screw_x"]:
        return g - cyl_y(GEAR_BORE_D / 2, -b, b, x, D["screw_z"])
    return g - d_profile(1.525, 1.025, -b, b, x, D["screw_z"])


def gearmotor():
    x, z, r = D["motor_x"], D["screw_z"], D["motor_d"] / 2
    y0 = PLATE_Y[1]
    body = cyl_y(r, y0, y0 + D["motor_len"], x, z)
    shaft = d_profile(1.5, 1.0, -2.5, y0, x, z)                               # Ø3 D-shaft through the motor plate
    return body + shaft


def motor_plate():
    """6 mm 6082 plate between the gear pair and the gearmotor; the motor is screwed to it by its face (2 x M2), the
    plate to the housing floor from below (2 x M3)."""
    x, z = D["motor_x"], D["screw_z"]
    zf = Z_BOT + G["wall"]
    pl = box(PLATE_X[0], PLATE_X[1], PLATE_Y[0], PLATE_Y[1], zf, Z_TOP - 0.5)
    pl -= cyl_y(4.0, PLATE_Y[0] - 1, PLATE_Y[1] + 1, x, z)                   # Ø8 for the gearbox boss and shaft
    for dx, dz in MOTOR_SCREWS:
        pl -= cyl_y(1.2, PLATE_Y[0] - 1, PLATE_Y[1] + 1, x + dx, z + dz)      # M2 clearance
    for xx in PLATE_FLOOR_HOLES:
        pl -= Pos(xx, sum(PLATE_Y) / 2, zf - 1) * Cylinder(1.25, 9, align=MIN)  # M3 tapped, 8 deep
    return pl


def rail():
    x0 = X1_HOUSING
    r = box(x0, x0 + R["rail_h"], -HALF_W + 2, HALF_W - 2, -R["rail_w"] / 2, R["rail_w"] / 2)
    for y in RAIL_HOLES:                                                    # Ø3.5 through, Ø6 x 3.3 counterbore
        r -= cyl_x(1.75, x0 - 1, x0 + R["rail_h"] + 1, y, 0.0) + cyl_x(3.0, x0 + R["rail_h"] - 3.3, x0 + R["rail_h"] + 1, y, 0.0)
    return r


# ------------------------------------------------------------------ moving parts (one jaw)
def _side(part, side):
    return part if side > 0 else mirror(part, Plane.XZ)


def carriage(q, side=1):
    x0 = X1_HOUSING + 2.0                                                   # body clears the housing face by 2 mm
    y0 = q + R["jaw_offset"]
    blk = box(x0, X_JAW, y0, y0 + R["carriage_l"], -R["carriage_w"] / 2, R["carriage_w"] / 2)
    blk -= box(x0 - 1, X1_HOUSING + R["rail_h"] + 0.1, y0 - 1, y0 + R["carriage_l"] + 1,
               -R["rail_w"] / 2 - 0.1, R["rail_w"] / 2 + 0.1)                 # channel around the rail
    return _side(blk, side)


def jaw(q, side=1):
    t = 6.0                                                                 # base plate thickness
    hw = max(R["carriage_w"], G["finger_w"]) / 2                            # base as wide as the finger: no notch
    base = box(X_JAW, X_JAW + t, q, q + R["jaw_offset"] + R["carriage_l"], -hw, hw)
    ear = box(X_JAW, X_JAW + t, q, q + 10, hw - 0.1, 22)                    # carries the nut-slider tongue
    beam = box(X_JAW, X_JAW + G["finger_len"], q + G["pad_t"], q + G["pad_t"] + G["finger_t"],
               -G["finger_w"] / 2, G["finger_w"] / 2)
    part = base + ear + beam
    y_root = q + G["pad_t"] + G["finger_t"]                                 # R1 in the finger root (FEA hot spot)
    root = [e for e in part.edges() if abs(e.center().X - (X_JAW + t)) < 1e-3 and abs(e.center().Y - y_root) < 1e-3
            and abs((e.end_point() - e.start_point()).Z) > 1]
    part = fillet(root, 1.0)
    yc = q + R["jaw_offset"] + R["carriage_l"] / 2                          # screw pattern centred on the carriage
    part -= cyl_x(1.9, X_JAW - 1, X_JAW + t + 1, q + 5.0, 16.0)              # M3 to the nut-slider tongue, 0.2 radial play
    for yy in (yc - R["hole_c"] / 2, yc + R["hole_c"] / 2):                  # 4 x M3 to the carriage (MGN9C pattern)
        for zz in (-R["hole_b"] / 2, R["hole_b"] / 2):
            part -= cyl_x(1.7, X_JAW - 1, X_JAW + t + 1, yy, zz)
    return _side(part, side)


def nut_slider(q, side=1):
    sx, sz = D["screw_x"], D["screw_z"]
    xf = X1_HOUSING - G["wall"] - 0.5                                       # 0.5 mm clear of the front wall
    block = box(sx - 7, xf, q, q + D["nut_len"], sz - 7, sz + 7)
    tongue = box(xf, X_JAW, q, q + D["nut_len"], 12, 20)
    ns = block + tongue - cyl_y(D["screw_d"] / 2, q - 1, q + D["nut_len"] + 1, sx, sz)
    ns -= cyl_x(1.25, X_JAW - 8, X_JAW + 1, q + 5.0, 16.0)                  # M3 tapped, 8 deep, for the jaw screw
    return _side(ns, side)


def pad(q, side=1):
    x1 = X_JAW + G["finger_len"]
    return _side(box(x1 - G["pad_len"], x1, q, q + G["pad_t"], -G["finger_w"] / 2 + 1, G["finger_w"] / 2 - 1), side)


# ------------------------------------------------------------------ groups
def static_parts():
    return {"flange": flange(), "housing": housing(), "cover": cover(), "bearing_block_l": bearing_block(1),
            "bearing_block_r": bearing_block(-1), "lead_screw": lead_screw(), "gear_screw": gear(D["screw_x"]),
            "gear_motor": gear(D["motor_x"]), "gearmotor": gearmotor(), "motor_plate": motor_plate(), "rail": rail(),
            "camera_bracket": camera_bracket(), "camera": camera()}


def moving_parts(q, side):
    return {"carriage": carriage(q, side), "jaw": jaw(q, side), "nut_slider": nut_slider(q, side), "pad": pad(q, side)}


def material_of(name):
    key = name[:-2] if name.endswith(("_l", "_r")) else name
    for k in sorted(MATERIAL, key=len, reverse=True):                       # longest name first (gearmotor, gear)
        if key.startswith(k):
            return k
    raise KeyError(name)


def mass_kg(name, part):
    k = material_of(name)
    if k in BOUGHT_MASS_KG:
        return BOUGHT_MASS_KG[k]
    return part.volume * 1e-9 * MATERIAL[k][1]


def assembly(opening_mm=None):
    q = (G["max_opening"] if opening_mm is None else opening_mm) / 2
    parts = dict(static_parts())
    for side, tag in ((1, "l"), (-1, "r")):
        for n, p in moving_parts(q, side).items():
            parts[f"{n}_{tag}"] = p
    return parts


def mass_properties(q=0.0):
    """Mass, centre of mass (gripper frame, m), part rows and inertia tensor about the centre of mass
    (kg*m^2, [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]) of the static group and of one jaw group at pad position q (mm).
    Each part is taken as homogeneous; a bought part's mass is spread over its CAD volume."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    def group(parts):
        m = 0.0; mc = [0.0, 0.0, 0.0]; rows = []; own = []
        for n, p in parts.items():
            mi = mass_kg(n, p); c = p.center()                              # volume centre (homogeneous parts)
            m += mi; mc = [mc[i] + mi * (c.X, c.Y, c.Z)[i] / 1000 for i in range(3)]
            rows.append((n, MATERIAL[material_of(n)][0], mi))
            g = GProp_GProps(); BRepGProp.VolumeProperties_s(p.wrapped, g)
            M = g.MatrixOfInertia(); k = mi / g.Mass() * 1e-6               # mm^5 (unit density) -> kg*m^2
            own.append((mi, [c.X / 1000, c.Y / 1000, c.Z / 1000],
                        [[M.Value(i, j) * k for j in (1, 2, 3)] for i in (1, 2, 3)]))
        com = [v / m for v in mc]
        I = [[0.0] * 3 for _ in range(3)]
        for mi, c, Ic in own:                                               # parallel axis theorem
            d = [c[i] - com[i] for i in range(3)]; dd = sum(v * v for v in d)
            for i in range(3):
                for j in range(3):
                    I[i][j] += Ic[i][j] + mi * ((dd if i == j else 0.0) - d[i] * d[j])
        return m, com, rows, [I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2]]
    return {"static": group(static_parts()), "jaw_left": group(moving_parts(q, 1)), "jaw_right": group(moving_parts(q, -1))}
