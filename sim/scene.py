"""The MuJoCo scene: the G1 (legs fixed) with the custom gripper on its right wrist, the workstation and the components.

Everything is built with MjSpec from cad/params.py and the CAD meshes in sim/assets (cad/build.py), so the scene, the
CAD and the calculations share one set of numbers. CAD meshes are the visuals; contacts use primitive shapes (boxes and
cylinders) that match the CAD dimensions, because MuJoCo collides meshes through their convex hull, which would fill
the rack compartments and the bin.

    uv run python sim/scene.py          # builds and checks the scene, writes sim/scene.xml
"""
import json, os, sys
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from sim.g1 import g1_fixed_spec, WRIST_BODY, HAND_MOUNT_X, ARM_CHAIN  # noqa: E402

ASSETS = os.path.join(ROOT, "sim", "assets")
MM = 0.001
GRIPPER_JOINTS = ["finger_left_joint", "finger_right_joint"]
DEFECT_MESH = {"gear": "gear_broken_tooth", "bearing": "bearing_open_shield", "shaft": "shaft_short",
               "bolt": "bolt_short", "housing": "housing_missing_hole"}                 # phase 5, from cad/build.py
N_RUST = 3                                    # corrosion patch geoms per part, hidden until sim/defects.py shows them
PARK = {name: (-0.6 - 0.12 * i, 0.9, 0.05) for i, name in enumerate(P.COMPONENTS)}   # parts wait off the workstation

COLOURS = {"steel": [0.62, 0.64, 0.68, 1], "alu": [0.80, 0.82, 0.86, 1], "dark": [0.18, 0.19, 0.21, 1],
           "belt": [0.12, 0.12, 0.13, 1], "frame": [0.30, 0.42, 0.58, 1], "rack": [0.85, 0.55, 0.15, 1],
           "bin": [0.75, 0.18, 0.15, 1], "table": [0.55, 0.57, 0.60, 1], "pad": [0.10, 0.10, 0.10, 1],
           "gripper": [0.20, 0.45, 0.75, 1], "brass": [0.75, 0.62, 0.30, 1]}


def _mesh(spec, name):
    spec.add_mesh(name=name, file=os.path.join(ASSETS, f"{name}.stl"), scale=[MM, MM, MM])


def _visual(body, mesh, rgba, density=0.0, pos=(0, 0, 0)):
    return body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=rgba, contype=0, conaffinity=0,
                         density=density, group=2, pos=list(pos))


def _box(body, name, pos, half, rgba=(0.5, 0.5, 0.5, 1.0), friction=0.6, **kw):
    # collision shapes live in group 3 (hidden by default); opaque so that rays (the light barrier) see them
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba),
                         friction=[friction, 0.005, 0.0001], density=0, group=3, **kw)


# ------------------------------------------------------------------ stations (static, in the world body)
def add_conveyor(spec, wb):
    c = P.CONV; cx, cy = c["centre_x"], P.conveyor_centre_y(); L = c["length"] * MM; W = c["belt_width"] * MM
    b = wb.add_body(name="conveyor", pos=[cx, cy, 0])
    _visual(b, "conveyor", COLOURS["frame"])
    t = c["belt_thickness"] * MM; z = P.SURFACE_Z
    _box(b, "belt", (0, 0, z - t / 2), (W / 2, L / 2, t / 2), friction=0.6, priority=2)   # its friction decides
    gx = W / 2 + 0.007
    for s in (-1, 1):
        _box(b, f"belt_guide_{'l' if s > 0 else 'r'}", (s * gx, 0, z + c["side_guide_h"] * MM / 2),
             (0.002, (L - 0.06) / 2, c["side_guide_h"] * MM / 2))
    _box(b, "belt_end_stop", (0, -L / 2 + 0.004, z + c["end_stop_h"] * MM / 2), ((W + 0.018) / 2, 0.004, c["end_stop_h"] * MM / 2))
    # light barrier across the belt, 70 mm before the end stop: the belt stops when a part breaks it
    b.add_site(name="light_barrier", pos=[0, -L / 2 + 0.008 + 0.07, z + 0.01], size=[W / 2, 0.001, 0.001],
               type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[1, 0.2, 0.2, 0.5], group=2)


def add_rack(spec, wb):
    r = P.RACK; Wmm, Dmm = P.rack_size_mm(); W, D = Wmm * MM, Dmm * MM; t = r["wall"] * MM; h = r["wall_h"] * MM; cw = r["cell"] * MM
    b = wb.add_body(name="rack", pos=[r["centre"][0], r["centre"][1], 0])
    _visual(b, "rack", COLOURS["rack"])
    z = P.SURFACE_Z
    _box(b, "rack_floor", (0, 0, z - r["floor"] * MM / 2), (W / 2, D / 2, r["floor"] * MM / 2))
    for i in range(r["cols"] + 1):
        _box(b, f"rack_wall_x{i}", (-W / 2 + t / 2 + i * (cw + t), 0, z + h / 2), (t / 2, D / 2, h / 2))
    for j in range(r["rows"] + 1):
        _box(b, f"rack_wall_y{j}", (0, -D / 2 + t / 2 + j * (cw + t), z + h / 2), (W / 2, t / 2, h / 2))
    for name, (col, row) in list(P.RACK_SLOT.items()) + [("spare", P.SPARE_SLOT)]:
        x, y = P.rack_slot_xy(col, row)
        wb.add_site(name=f"slot_{name}", pos=[x, y, z + 0.001], size=[0.01, 0.01, 0.001],
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER, rgba=[0.2, 0.8, 0.3, 0.6], group=2)


def add_inspection(spec, wb):
    s = P.INSPECT; tx, ty = s["top"][0] * MM, s["top"][1] * MM; th = s["top_thickness"] * MM
    b = wb.add_body(name="inspection", pos=[s["centre"][0], s["centre"][1], 0])
    _visual(b, "inspection", COLOURS["table"])
    _box(b, "inspection_top", (0, 0, P.SURFACE_Z - th / 2), (tx / 2, ty / 2, th / 2))
    # RGB-D camera above the table, looking straight down (used by the vision phase)
    b.add_camera(name="inspection_cam", pos=[0, 0, P.SURFACE_Z + s["cam_h"]], quat=[1, 0, 0, 0], fovy=58)


def add_bin(spec, wb):
    bn = P.BIN; x, y = bn["size"][0] * MM, bn["size"][1] * MM; h = bn["height"] * MM; t = bn["wall"] * MM
    z0 = bn["rim_z"] - h
    b = wb.add_body(name="reject_bin", pos=[bn["centre"][0], bn["centre"][1], 0])
    _visual(b, "reject_bin", COLOURS["bin"])
    _box(b, "bin_floor", (0, 0, z0 + t / 2), (x / 2, y / 2, t / 2))
    for s in (-1, 1):
        _box(b, f"bin_wall_x{s}", (s * (x / 2 - t / 2), 0, z0 + h / 2), (t / 2, y / 2, h / 2))
        _box(b, f"bin_wall_y{s}", (0, s * (y / 2 - t / 2), z0 + h / 2), (x / 2, t / 2, h / 2))


# ------------------------------------------------------------------ components (free bodies)
def add_components(spec, wb):
    dens = {"gear": P.STEEL, "bearing": P.STEEL, "shaft": P.STEEL, "bolt": P.STEEL, "housing": P.ALUMINIUM}
    rgba = {"gear": COLOURS["brass"], "bearing": COLOURS["steel"], "shaft": COLOURS["steel"], "bolt": COLOURS["dark"],
            "housing": COLOURS["alu"]}
    to_x = [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]                     # cylinder axis z -> x
    for name in P.COMPONENTS:
        b = wb.add_body(name=name, pos=list(PARK[name]))
        b.add_freejoint(name=f"{name}_free")
        _visual(b, name, rgba[name], density=dens[name]).name = f"{name}_vis"
        # defective look (phase 5): same body, the defect mesh and corrosion patches; alpha 0 = not rendered
        _visual(b, DEFECT_MESH[name], rgba[name][:3] + [0.0]).name = f"{name}_defect_vis"
        for k in range(N_RUST):
            b.add_geom(name=f"{name}_rust{k}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.003, 0.003, 0.0006],
                       rgba=[0.45, 0.22, 0.08, 0.0], contype=0, conaffinity=0, density=0, group=2, material="rust")
        kw = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, density=0, group=3, rgba=[0.5, 0.5, 0.5, 1],
                  friction=[0.6, 0.005, 0.0005], condim=6)   # sliding, torsional, rolling (steel on belt or tray)
        if name == "gear":
            b.add_geom(name="gear_col", size=[P.GEAR["module"] * (P.GEAR["teeth"] + 2) / 2 * MM, P.GEAR["width"] / 2 * MM, 0], **kw)
        elif name == "bearing":
            b.add_geom(name="bearing_col", size=[P.BEARING["od"] / 2 * MM, P.BEARING["width"] / 2 * MM, 0], **kw)
        elif name == "shaft":
            b.add_geom(name="shaft_col", size=[P.SHAFT["d"] / 2 * MM, P.SHAFT["length"] / 2 * MM, 0], quat=to_x, **kw)
        elif name == "bolt":
            bo = P.BOLT; total = bo["head_h"] + bo["length"]
            b.add_geom(name="bolt_shank_col", size=[bo["d"] / 2 * MM, bo["length"] / 2 * MM, 0], quat=to_x,
                       pos=[(-total / 2 + bo["head_h"] + bo["length"] / 2) * MM, 0, 0], **kw)
            kw["type"] = mujoco.mjtGeom.mjGEOM_BOX
            b.add_geom(name="bolt_head_col", size=[bo["head_h"] / 2 * MM, bo["head_af"] / 2 * MM, bo["head_af"] / 2 * MM],
                       pos=[(-total / 2 + bo["head_h"] / 2) * MM, 0, 0], **kw)
        elif name == "housing":
            kw["type"] = mujoco.mjtGeom.mjGEOM_BOX
            b.add_geom(name="housing_col", size=[v / 2 * MM for v in P.HOUSING["size"]], **kw)


# ------------------------------------------------------------------ the custom gripper
def _gripper_masses():
    """Masses and centres of mass of the gripper's static group and jaw groups, from the CAD (cad/build.py)."""
    path = os.path.join(ROOT, "cad", "mass_properties.json")
    with open(path) as f:
        return json.load(f)


def add_gripper(spec, parent=None, pos=(HAND_MOUNT_X, 0, 0), quat=(1, 0, 0, 0)):
    """The custom gripper, on the G1's right wrist (default) or on another body (phase 6: a floating base)."""
    g = P.GRIPPER; wrist = spec.body(WRIST_BODY) if parent is None else parent
    palm_len, palm_w, palm_h = (v * MM for v in g["palm"])
    mp = _gripper_masses()
    gb = wrist.add_body(name="gripper", pos=list(pos), quat=list(quat))
    gb.mass = mp["static"]["mass_kg"]; gb.ipos = mp["static"]["com_m"]
    gb.fullinertia = mp["static"]["inertia_kgm2"]                           # from the CAD solids (cad/build.py)
    gb.explicitinertial = True
    _visual(gb, "gripper_palm", COLOURS["gripper"])
    _visual(gb, "wrist_camera", COLOURS["dark"])
    _box(gb, "flange_col", (g["flange_t"] / 2 * MM, 0, 0), (g["flange_t"] / 2 * MM, g["flange_d"] / 2 * MM, g["flange_d"] / 2 * MM))
    _box(gb, "palm_col", (g["flange_t"] * MM + palm_len / 2, 0, 0), (palm_len / 2, palm_w / 2, palm_h / 2))
    gb.add_site(name="tcp", pos=[P.tcp_offset_m(), 0, 0], size=[0.006, 0, 0], rgba=[1, 0.3, 0.1, 1], group=2)
    # wrist RGB-D camera (Intel RealSense D405) on its bracket on top of the cover, front glass flush with the jaw
    # face; the camera frame sits at the depth origin, 3.7 mm behind the glass (cad/params.py WRIST_CAM)
    x0c, x1c, y0c, y1c, z0c, z1c = (v * MM for v in P.wrist_cam_box_mm())
    x0c -= P.WRIST_CAM["bracket_t"] * MM                                    # the bracket upright behind the camera
    _box(gb, "wrist_cam_col", ((x0c + x1c) / 2, 0, (z0c + z1c) / 2), ((x1c - x0c) / 2, (y1c - y0c) / 2, (z1c - z0c) / 2))
    bx0, bx1 = (v * MM for v in P.WRIST_CAM["bracket_x"])
    _box(gb, "cam_bracket_col", ((bx0 + x1c) / 2, 0, (palm_h / 2 + z0c) / 2), ((x1c - bx0) / 2, (y1c - y0c) / 2, (z0c - palm_h / 2) / 2))
    gb.add_camera(name="wrist_cam", pos=list(P.wrist_cam_pos_m()), xyaxes=[0, -1, 0, 0, 0, 1], fovy=P.WRIST_CAM["fovy"])

    # jaw bodies sit at the gripper origin; their meshes are modelled in the gripper frame with the pad face at y = 0,
    # and the slide joint value is the pad's distance from the centre plane (half the opening)
    x0 = P.jaw_face_x() * MM
    q_lo, q_hi = g["min_opening"] / 2 * MM, g["max_opening"] / 2 * MM
    for side, name in ((+1, "left"), (-1, "right")):
        jm = mp[f"jaw_{name}"]
        fb = gb.add_body(name=f"finger_{name}", pos=[0, 0, 0])
        fb.mass = jm["mass_kg"]; fb.ipos = jm["com_m"]; fb.inertia = [1.5e-5, 2.5e-5, 2.5e-5]
        fb.explicitinertial = True
        fb.add_joint(name=f"finger_{name}_joint", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, side, 0],
                     range=[q_lo, q_hi], damping=5.0, armature=0.01)
        _visual(fb, f"finger_{name}", COLOURS["gripper"])
        ft = g["finger_t"] * MM; pt = g["pad_t"] * MM
        _box(fb, f"finger_{name}_col", (x0 + g["finger_len"] / 2 * MM, side * (pt + ft / 2), 0),
             (g["finger_len"] / 2 * MM, ft / 2, g["finger_w"] / 2 * MM))
        _box(fb, f"pad_{name}", (x0 + (g["finger_len"] - g["pad_len"] / 2) * MM, side * pt / 2, 0),
             (g["pad_len"] / 2 * MM, pt / 2, (g["finger_w"] - 2) / 2 * MM), rgba=COLOURS["pad"], friction=P.RUBBER_MU,
             condim=4, priority=1, solref=[0.005, 1])
    # One drive for both jaws (lead screw with a right- and a left-hand half): the right jaw is coupled to the left
    # one (equal travel), and a single position servo on the coupled pair squeezes with at most 2 x 40 N, i.e. 40 N
    # per finger (the real gripper limits the motor current). Its set point may lie below the closed stop, so that
    # with a part between the pads the servo pushes at its force limit.
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="finger_left_joint", name2="finger_right_joint",
                      data=[0, 1, 0, 0, 0] + [0] * 7, solref=[0.005, 1])
    spec.add_actuator(name="gripper", target="finger_left_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                      gainprm=[20000] + [0] * 9, biasprm=[0, -20000, -300] + [0] * 7,
                      ctrlrange=[-0.01, q_hi], ctrllimited=1,
                      forcerange=[-2 * g["max_force_n"], 2 * g["max_force_n"]], forcelimited=1)
    spec.add_exclude(bodyname1="finger_left", bodyname2="finger_right")
    if parent is not None:
        return gb
    spec.add_exclude(bodyname1="right_wrist_roll_link", bodyname2="right_wrist_yaw_link")   # Menagerie meshes overlap
    for b in ("finger_left", "finger_right", "gripper"):                    # gripper against its own wrist links
        spec.add_exclude(bodyname1=b, bodyname2="right_wrist_pitch_link")
        spec.add_exclude(bodyname1=b, bodyname2="right_wrist_roll_link")


# ------------------------------------------------------------------ environment
def add_environment(spec, head_cam=True):
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1920; spec.visual.global_.offheight = 1080
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]; spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.42, 0.43, 0.45], rgb2=[0.38, 0.39, 0.41], width=300, height=300,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.5, 0.5, 0.52])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.85, 0.87, 0.9], rgb2=[0.55, 0.58, 0.62], width=512, height=3072)
    m = spec.add_material(name="floor_mat", texrepeat=[8, 8], texuniform=True, reflectance=0.05)
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor_mat")
    wb.add_light(pos=[0.5, 0, 3.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6], castshadow=1)
    wb.add_light(pos=[1.5, 1.5, 2.5], dir=[-0.5, -0.5, -0.7], diffuse=[0.3, 0.3, 0.3], castshadow=0)
    wb.add_camera(name="overview", pos=[1.55, -0.75, 1.55], xyaxes=[0.45, 0.89, 0, -0.45, 0.23, 0.86], fovy=50)
    wb.add_camera(name="front", pos=[1.35, 0.12, 1.25], xyaxes=[-0.09, 1, 0, -0.55, -0.05, 0.83], fovy=50)
    # head RGB-D camera (the G1 carries a depth camera in its head; placed on the torso, looking at the workspace)
    if head_cam:
        spec.body("torso_link").add_camera(name="head_cam", pos=[0.06, 0, 0.45], xyaxes=[0, -1, 0, 0.8, 0, 0.6], fovy=42.5)


def build_spec():
    spec = g1_fixed_spec()
    spec.modelname = "humanoid_iq_workstation"
    spec.compiler.alignfree = False          # keep each part's body frame = its CAD frame (grasp points are given in it)
    spec.compiler.meshdir = os.path.join(ROOT, "thirdparty", "unitree_g1", "assets")
    for name in ["conveyor", "rack", "inspection", "reject_bin", "gripper_palm", "wrist_camera", "finger_left", "finger_right"]:
        _mesh(spec, name)
        spec.mesh(name).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for name in P.COMPONENTS:                                               # exact volume: bores stay empty
        _mesh(spec, name)
        spec.mesh(name).inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT
    for name in DEFECT_MESH.values():                                       # visual only (no mass)
        _mesh(spec, name)
    spec.add_material(name="rust", specular=0.02, shininess=0.0, reflectance=0.0)   # matte corrosion patches
    add_environment(spec)
    wb = spec.worldbody
    add_conveyor(spec, wb); add_rack(spec, wb); add_inspection(spec, wb); add_bin(spec, wb)
    add_components(spec, wb)
    add_gripper(spec)
    return spec


def build():
    spec = build_spec()
    model = spec.compile()
    return spec, model


def reset(model, data):
    """Standing pose, gripper open, parts parked."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id) if model.nkey else mujoco.mj_resetData(model, data)
    for name, p in PARK.items():
        adr = model.jnt_qposadr[model.joint(f"{name}_free").id]
        data.qpos[adr:adr + 3] = p; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    for j in GRIPPER_JOINTS:
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = P.GRIPPER["max_opening"] / 2000
    data.ctrl[:] = 0
    for i in range(model.nu):                                               # hold the current joint positions
        jid = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[jid]]
    mujoco.mj_forward(model, data)


if __name__ == "__main__":
    spec, model = build()
    # The keyframe must cover the new joints: extend 'stand' with the parked parts and an open gripper
    data = mujoco.MjData(model)
    reset(model, data)
    xml_path = os.path.join(ROOT, "sim", "scene.xml")
    with open(xml_path, "w") as f:
        f.write(spec.to_xml())
    for name in P.COMPONENTS:
        print(f"{name:8s} mass {model.body(name).mass[0] * 1000:6.1f} g")
    print(f"bodies {model.nbody}  joints {model.njnt}  actuators {model.nu}  geoms {model.ngeom}")
    print(f"gripper mass {sum(model.body(b).mass[0] for b in ('gripper', 'finger_left', 'finger_right')):.3f} kg")
    print("tcp at", np.round(data.site("tcp").xpos, 3))
    con = [(model.geom(data.contact[i].geom1).name or model.body(model.geom_bodyid[data.contact[i].geom1]).name,
            model.geom(data.contact[i].geom2).name or model.body(model.geom_bodyid[data.contact[i].geom2]).name)
           for i in range(data.ncon)]
    print("contacts at reset:", con)
    print("wrote", os.path.relpath(xml_path, ROOT))
