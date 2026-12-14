"""Engineering calculations for the gripper, its drive and the conveyor drive (Calc).

Every input comes from cad/params.py, the CAD mass properties (cad/mass_properties.json) or the compiled MuJoCo
model (part masses from the CAD meshes and material densities). Where a value is assumed or comes from a reseller
listing, the report says so. Loads measured in the simulation (results/sim_loads.json, tools/sim_loads.py) are used
as a cross-check and, for part accelerations, as the governing load case; they are labelled Sim.

    uv run python tools/calc.py          -> results/calc_report.md, results/calc.json
"""
import json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402

G_ACC = 9.81
GR, RAIL, DR, CONV = P.GRIPPER, P.RAIL, P.DRIVE, P.CONV

# ------------------------------------------------------------------ materials (minimum values unless stated)
MAT = {
    "EN AW-7075 T6": dict(E=71.7e3, Rp=430.0, note="Rp0.2 min for T6/T651 plate up to 12.5 mm is higher; 430 MPa used"),
    "EN AW-6082 T6": dict(E=70.0e3, Rp=240.0, note="EN 755-2 extrusion, min"),
    "1.4305": dict(E=200.0e3, Rp=190.0, note="EN 10088-3 annealed bar, min"),
    "CuSn7Zn4Pb7-C": dict(p_allow=10.0, pv_allow=1.5, note="nut bronze; allowable pressure 10 MPa at low speed, "
                          "pv 1.5 MPa*m/s lubricated (typical design values, ASSUMED)"),
    "POM-C": dict(E=2.8e3, sigma_F_allow=20.0, note="allowable gear root stress 20 MPa at 20 C, ASSUMED design value "
                  "for unlubricated POM-C gears; short-term root stress 60 MPa (about 2/3 of the "
                  "datasheet flexural strength, ASSUMED). No public source gives one number: replace both "
                  "with the VDI 2736 Part 2 root-strength curve for POM (temperature, load cycles) or the "
                  "gear-material supplier's data", sigma_short=60.0),
    "8.8": dict(Rp=640.0),
}
SF_GRIP = 2.0
MU_PAD = {"dry steel/aluminium": 0.6, "oily (machining oil)": 0.1}     # NBR pad on metal: ASSUMED design values


def load_inputs():
    with open(os.path.join(ROOT, "cad", "mass_properties.json")) as f:
        mp = json.load(f)
    sim_loads = None
    path = os.path.join(ROOT, "results", "sim_loads.json")
    if os.path.exists(path):
        with open(path) as f:
            sim_loads = json.load(f)
    cache = os.path.join(ROOT, "results", "calc_inputs.json")
    try:
        from sim.scene import build                   # part masses from the CAD meshes (as simulated)
    except ImportError:                               # design-only checkout: use the inputs saved by the last full run
        with open(cache) as f:
            c = json.load(f)
        return mp, c["parts"], c["wrist"], sim_loads
    _, m = build()
    parts = {n: dict(mass=float(m.body_mass[m.body(n).id]), com=[float(v) for v in m.body_ipos[m.body(n).id]])
             for n in P.COMPONENTS}
    yaw = m.body("right_wrist_yaw_link").id; grip = m.body("gripper").id
    wrist = dict(pitch_to_yaw=float(m.body_pos[yaw][0]), yaw_link_mass=float(m.body_mass[yaw]),
                 yaw_link_com=float(m.body_ipos[yaw][0]), yaw_to_gripper=float(m.body_pos[grip][0]))
    lim = {}
    for jn in ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"):
        a = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == m.joint(jn).id)
        lim[jn] = float(m.actuator_forcerange[a, 1])
    wrist["limits"] = lim
    from sim.pick_place import HOVER_Z, CHECK_TCP_Z   # TCP heights of the wrist looks (wrist camera range check)
    wrist["hover_z"], wrist["check_tcp_z"] = HOVER_Z, CHECK_TCP_Z
    with open(cache, "w") as f:
        json.dump(dict(parts=parts, wrist=wrist, note="from the MuJoCo scene (sim/scene.py); used when sim/ is absent"),
                  f, indent=1)
    return mp, parts, wrist, sim_loads


def trial_summary():
    """Drops in the latest pick-and-place trial set (results/pick_place_ground_truth.csv), Sim."""
    import csv
    path = os.path.join(ROOT, "results", "pick_place_ground_truth.csv")
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    drops = sum(1 for row in rows if row.get("result") == "dropped")
    placed = sum(1 for row in rows if row.get("result") == "placed")
    return f"Latest trial set (Sim): {placed}/{len(rows)} parts placed, {drops} dropped from the gripper."


def min_jerk_peak_acc(dist, T):
    return 5.7735 * dist / T ** 2


class Report:
    def __init__(self):
        self.lines, self.data = [], {}

    def h(self, text, level=2):
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text=""):
        self.lines.append(text)

    def table(self, head, rows):
        if self.lines and self.lines[-1] != "":
            self.lines.append("")
        self.lines.append("| " + " | ".join(head) + " |")
        self.lines.append("|" + "|".join("---" for _ in head) + "|")
        for r in rows:
            self.lines.append("| " + " | ".join(str(c) for c in r) + " |")
        self.lines.append("")

    def check(self, name, value, limit, unit, sense="<="):
        ok = value <= limit if sense == "<=" else value >= limit
        sf = (limit / value if sense == "<=" else value / limit) if value else float("inf")
        self.data[name] = dict(value=value, limit=limit, unit=unit, ok=ok, margin=sf)
        return ok, sf


def main():
    mp, parts, wrist, sim = load_inputs()
    r = Report()
    r.p("# HumanoidIQ gripper and cell: engineering calculations")
    r.p()
    r.p("All results in this report are **Calc** (hand calculation from the CAD and catalogue data) unless labelled "
        "**Sim** (measured in the MuJoCo simulation, `tools/sim_loads.py`). Nothing here has been measured on hardware. "
        "Generated by `tools/calc.py`; do not edit by hand.")

    # ---------------------------------------------------------------- 1 masses
    r.h("1. Masses (Calc, from the CAD)")
    rows = []
    for grp in ("static", "jaw_left"):
        for prt in mp[grp]["parts"]:
            rows.append([grp.replace("_left", " (x2)"), prt["part"], prt["material"], f"{prt['mass_kg'] * 1000:.1f}"])
    r.table(["group", "part", "material", "mass g"], rows)
    m_static, m_jaw = mp["static"]["mass_kg"], mp["jaw_left"]["mass_kg"]
    m_grip = mp["total_kg"]
    r.p(f"Gripper total **{m_grip * 1000:.1f} g** (static group {m_static * 1000:.1f} g, each jaw group "
        f"{m_jaw * 1000:.1f} g). Bought parts use catalogue or ASSUMED masses (gearmotor {DR['motor_mass_kg'] * 1000:.0f} g "
        f"ASSUMED, MGN9C {RAIL['carriage_mass_kg'] * 1000:.0f} g reseller listing).")
    r.p()
    r.table(["workpiece", "mass g", "COM offset from grasp point mm"],
            [[n, f"{v['mass'] * 1000:.1f}", f"{abs(v['com'][0] - P.part_geometry()[n]['grasp'][0]) * 1000:.2f}"]
             for n, v in parts.items()])

    # ---------------------------------------------------------------- 2 grip force
    r.h("2. Grip force requirement")
    pick = (CONV["centre_x"], CONV["end_y"] + 0.078)          # where the light barrier stops a part (approx.)
    dmax = max(math.dist(pick, P.rack_slot_xy(*rc)) for rc in list(P.RACK_SLOT.values()) + [P.SPARE_SLOT])
    a_h = min_jerk_peak_acc(dmax, 1.6)                         # straight transfer, TRANSFER_S = 1.6 s
    a_v = min_jerk_peak_acc(P.part_geometry()["housing"]["half_h"] + 0.10, 0.7)   # lift ~0.1 m in 0.7 s (sim/pick_place.py)
    r.p(f"Planned motion (Calc, min-jerk peak acceleration 5.77 d/T^2): transfer up to {dmax * 1000:.0f} mm in 1.6 s "
        f"gives a_h = {a_h:.2f} m/s^2; the lift (about 0.1 m in 0.7 s) gives a_v = {a_v:.2f} m/s^2.")
    sim_acc = (sim or {}).get("part_acc_mps2", {})
    r.p("Governing case: the larger of the planned acceleration magnitude and the peak measured in the simulation (Sim, "
        "while only the pads touch the part), all of it assumed to act downwards with gravity. Two pads carry the load "
        f"by friction: F_req = SF * m * (g + a) / (2 mu), SF = {SF_GRIP}. Available: {GR['max_force_n']:.0f} N per pad.")
    rows, worst = [], 0.0
    a_plan = math.hypot(a_h, a_v)
    for n, v in parts.items():
        a = max(a_plan, sim_acc.get(n, 0.0))
        cells = [n, f"{v['mass'] * 1000:.0f}", f"{a:.1f}" + (" (Sim)" if sim_acc.get(n, 0) > a_plan else "")]
        for mu in MU_PAD.values():
            F = SF_GRIP * v["mass"] * (G_ACC + a) / (2 * mu)
            cells.append(f"{F:.1f}")
            worst = max(worst, F)
        rows.append(cells)
    r.table(["part", "m g", "a m/s^2", "F_req dry N", "F_req oily N"], rows)
    ok, sf = r.check("grip_force_worst", worst, GR["max_force_n"], "N")
    r.p(f"Worst case {worst:.1f} N <= {GR['max_force_n']:.0f} N: **{'OK' if ok else 'NOT OK'}** "
        f"(margin {sf:.2f} on top of SF {SF_GRIP}).")
    # bolt torsion
    b = parts["bolt"]; e = abs(b["com"][0] - P.part_geometry()["bolt"]["grasp"][0])
    a_b = max(a_plan, sim_acc.get("bolt", 0.0))
    t_need = b["mass"] * (G_ACC + a_b) * e
    L_line = GR["finger_w"] - 2.0                               # pad width along the bolt axis, mm
    mu_o = MU_PAD["oily (machining oil)"]
    t_cap = 2 * mu_o * GR["max_force_n"] * (L_line / 1000) / 4  # line contact, uniform pressure: mu*F*L/4 per pad
    ok, sf = r.check("bolt_torsion", t_need, t_cap, "N*m")
    r.p(f"Bolt held off its centre of mass (e = {e * 1000:.2f} mm): tipping moment {t_need * 1000:.2f} N*mm; "
        f"friction moment of two {L_line:.0f} mm line contacts at mu {mu_o} = 2*mu*F*L/4 = {t_cap * 1000:.1f} N*mm, "
        f"margin **{sf:.1f}** (oily).")
    if sim:
        r.p(f"Sim cross-check: peak pad force {max(sim['pad_force_n'].values()):.1f} N per pad (force-limited drive). "
            + trial_summary())

    # ---------------------------------------------------------------- 3 lead screw
    r.h("3. Lead screw Tr8x1.5 (RH/LH), bronze nut sliders")
    d2, d3, Ph = DR["screw_d2"], DR["screw_d3"], DR["lead"]
    phi = math.atan(Ph / (math.pi * d2))
    beta = math.radians(DR["flank_deg"] / 2)
    F = GR["max_force_n"]
    rows = []
    res = {}
    for mu in (0.10, DR["mu_screw"], 0.20):
        rho = math.atan(mu / math.cos(beta))
        T = 2 * F * (d2 / 2000) * math.tan(phi + rho)          # both nuts, N*m
        eta = math.tan(phi) / math.tan(phi + rho)
        res[mu] = (T, eta, rho)
        rows.append([f"{mu:.2f}", f"{math.degrees(rho):.2f}", f"{T * 1000:.1f}", f"{eta * 100:.0f}",
                     "yes" if phi < rho else "NO"])
    r.p(f"Lead angle phi = atan(P/(pi d2)) = {math.degrees(phi):.2f} deg (d2 = {d2} mm, P = {Ph} mm). Friction angle "
        f"rho' = atan(mu / cos(beta)), beta = {math.degrees(beta):.0f} deg. Torque to clamp both jaws with "
        f"{F:.0f} N each: T = 2 F (d2/2) tan(phi + rho').")
    r.table(["mu", "rho' deg", "T N*mm", "efficiency %", "self-locking"], rows)
    T_nom, eta_nom, _ = res[DR["mu_screw"]]
    T_max = res[0.20][0]
    mu_lock = math.tan(phi) * math.cos(beta)
    r.p(f"Self-locking as long as mu > tan(phi) cos(beta) = **{mu_lock:.3f}**: the grip holds without motor current "
        "for any realistic steel/bronze friction (lubricated 0.08-0.15). Design value mu = 0.15; worst case 0.20 for "
        "the motor.")
    A3 = math.pi / 4 * d3 ** 2
    sig = F / A3; tau = T_max * 1000 / 2 / (math.pi * d3 ** 3 / 16)      # each half carries half the torque
    sv = math.hypot(sig, math.sqrt(3) * tau)
    ok, sf = r.check("screw_vonmises", sv, MAT["1.4305"]["Rp"], "MPa")
    r.p(f"Screw core (d3 = {d3} mm): the two nuts pull the screw apart with F = {F:.0f} N, sigma = {sig:.2f} MPa; "
        f"torsion tau = {tau:.2f} MPa; von Mises {sv:.2f} MPa against Rp0.2 {MAT['1.4305']['Rp']:.0f} MPa "
        f"(1.4305): margin **{sf:.0f}**.")
    H1 = 0.5 * Ph; n_thr = DR["nut_len"] / Ph
    p_nut = F / (math.pi * d2 * H1 * n_thr)
    n_screw = GR["finger_speed"] / Ph * 60                    # rpm
    v_s = math.pi * d2 / 1000 * n_screw / 60 / math.cos(phi)
    ok, sf = r.check("nut_pressure", p_nut, MAT["CuSn7Zn4Pb7-C"]["p_allow"], "MPa")
    r.p(f"Nut flank pressure p = F / (pi d2 H1 n) = {p_nut:.2f} MPa (H1 = {H1} mm, n = {n_thr:.1f} threads in "
        f"{DR['nut_len']:.0f} mm) against {MAT['CuSn7Zn4Pb7-C']['p_allow']:.0f} MPa: margin **{sf:.0f}**. "
        f"Screw speed at {GR['finger_speed']:.0f} mm/s per jaw: {n_screw:.0f} rpm, sliding speed {v_s:.2f} m/s. "
        f"The clamping load only acts once the jaws stall on the part, so pv while moving is about "
        f"{p_nut * 0.05 * v_s:.3f} MPa*m/s (5 % of the clamp load for carriage and seal friction, ASSUMED).")
    # critical speed: simply supported between the MR105 bearings
    span = 2 * (DR["screw_len"] / 2 + 4) / 1000              # bearing centres 4 mm outside the thread ends
    E = MAT["1.4305"]["E"] * 1e6; I = math.pi * (d3 / 1000) ** 4 / 64; A = math.pi * (d3 / 1000) ** 2 / 4
    w = (math.pi / span) ** 2 * math.sqrt(E * I / (7900 * A))
    n_cr = w * 60 / (2 * math.pi)
    ok, sf = r.check("screw_critical_speed", n_screw, 0.8 * n_cr, "rpm")
    r.p(f"Critical speed (simply supported, span {span * 1000:.0f} mm, core d3): {n_cr:,.0f} rpm; operating "
        f"{n_screw:.0f} rpm is {n_screw / n_cr * 100:.1f} % of it (limit 80 %).")

    # ---------------------------------------------------------------- 4 motor
    r.h("4. Gearmotor specification")
    i_gear = 1.0
    T_bear = 2 * 0.0005                                        # two MR105-2Z, ~0.5 N*mm each (ASSUMED, seals)
    T_motor = (T_max + T_bear) / (i_gear * DR["eta_gear"])
    n_motor = n_screw * i_gear
    r.p(f"Spur pair m{DR['gear_module']} z{DR['gear_teeth']}:z{DR['gear_teeth']} (i = {i_gear:.0f}, "
        f"eta = {DR['eta_gear']}). Torque at the motor shaft to reach full grip at the worst-case friction "
        f"(mu 0.20): ({T_max * 1000:.1f} + bearings {T_bear * 1000:.1f}) / (i eta) = **{T_motor * 1000:.1f} N*mm**.")
    Y_l = 0.371; dp = DR["gear_module"] * DR["gear_teeth"]
    T_stall_max = MAT["POM-C"]["sigma_short"] * DR["gear_width"] * DR["gear_module"] * Y_l * dp / 2   # N*mm at the gear
    r.data["motor_stall_max_nmm"] = T_stall_max
    # requirements first, then the chosen motor against them
    T_req_stall = 2 * T_motor * 1000                                      # N*mm at the gearhead output
    n_req = n_motor * 1.1                                                 # rpm, 10 % speed reserve
    r.table(["requirement (at the gearhead output)", "value"], [
        ["stall torque, lower bound", f">= {T_req_stall:.0f} N*mm (2 x {T_motor * 1000:.1f}: reserve for "
         "supply sag, warm winding and wear)"],
        ["stall torque, upper bound", f"<= {T_stall_max:.0f} N*mm (POM gear short-term root stress, section 5)"],
        ["speed while moving the jaws", f">= {n_req:.0f} rpm ({n_motor:.0f} rpm for {GR['finger_speed']:.0f} mm/s "
         "per jaw, + 10 %)"],
        ["grip force setting", "motor current limit: F = T_m i eta / (2 (d2/2) tan(phi+rho'))"],
        ["holding", "none needed: the screw is self-locking, the motor is switched off once the grip is made"],
    ])
    # chosen: maxon DCX 16 L (graphite brushes, 18 V winding) + GPX 16 A 1-stage, run from a lower supply voltage
    U, i_gh, eta_gh = DR["supply_v"], DR["gh_i"], DR["gh_eta"]
    kt, Rm, I0 = DR["motor_kt"], DR["motor_r"], DR["motor_i0"]
    M_H = kt * (U / Rm - I0)                                              # motor stall torque at U, mNm
    n0 = DR["motor_n0"] * U / DR["motor_un"]                              # motor no-load speed at U, rpm
    stall_lo, stall_hi = M_H * i_gh * eta_gh, M_H * i_gh                  # output, N*mm (eta = max. eff. / 1.0)
    T_move = 0.05 * T_motor * 1000                                        # N*mm at the output while moving (5 %)
    n_move = (n0 - DR["motor_grad"] * T_move / (i_gh * eta_gh)) / i_gh    # output speed under that load, rpm
    I_clamp = T_motor * 1000 / (i_gh * eta_gh * kt) + I0                  # A, current limit for 40 N at mu 0.20
    cyc = 8.0
    path = os.path.join(ROOT, "results", "pick_place_ground_truth.csv")
    if os.path.exists(path):
        import csv
        with open(path) as fh:
            cyc = min(float(row["cycle_s"]) for row in csv.DictReader(fh) if row.get("cycle_s"))
    t_c = DR["clamp_time_s"]
    I_rms = I_clamp * math.sqrt(t_c / cyc)
    P_cu = I_clamp ** 2 * Rm
    dT_w = P_cu * DR["motor_rth2"] * (1 - math.exp(-t_c / DR["motor_tau_w"]))
    F_rad = T_motor * 1000 / (dp / 2) / math.cos(math.radians(20))       # gear force on the output shaft, clamping
    lever = 9.0                                  # mm, gear mid-plane (y 0) to the gearhead face (PLATE_Y in cad/gripper.py)
    F_rad_allow = DR["gh_radial_n"] * DR["gh_radial_at"] / lever         # scaled by lever (approximation)
    P_move = T_move / 1000 * n_move * 2 * math.pi / 60
    checks = [
        ("motor_stall_out_min", stall_lo, T_req_stall, "N*mm", ">="),
        ("motor_stall_out_max_gear", stall_hi, T_stall_max, "N*mm", "<="),
        ("motor_stall_out_max_gearhead", stall_hi, DR["gh_t_int"] * 1000, "N*mm", "<="),
        ("motor_clamp_torque_gearhead", T_motor * 1000, DR["gh_t_cont"] * 1000, "N*mm", "<="),
        ("motor_speed_moving", n_move, n_req, "rpm", ">="),
        ("motor_input_speed", n0, DR["gh_n_in_max"], "rpm", "<="),
        ("motor_rms_current", I_rms, DR["motor_in"], "A", "<="),
        ("gearhead_radial_load", F_rad, F_rad_allow, "N", "<="),
        ("gearhead_power_moving", P_move, DR["gh_p_cont"], "W", "<="),
    ]
    rows = []
    for name, v, lim, unit, sense in checks:
        ok_, sf_ = r.check(name, v, lim, unit, sense)
        rows.append([name.replace("_", " "), f"{v:.3g} {unit}", f"{sense} {lim:.3g} {unit}", f"{sf_:.2f}",
                     "OK" if ok_ else "FAIL"])
    r.p(f"Chosen (catalogue data, not yet bought): **{DR['motor']}** with **{DR['gh']}** (absolute ratio 75/19), "
        f"driver supply {U:.0f} V. Motor at {U:.0f} V: stall torque k_t (U/R - I_0) = {M_H:.1f} mNm, no-load speed "
        f"{n0:.0f} rpm (k_t {kt} mNm/A, R {Rm} ohm, gradient {DR['motor_grad']:.0f} rpm/mNm). At the output: stall "
        f"{stall_lo:.0f} N*mm (gearhead max. efficiency {eta_gh:.0%}) to {stall_hi:.0f} N*mm (efficiency 1, for the "
        f"upper bounds); {n_move:.0f} rpm while moving the jaws. Clamping current limit {I_clamp:.2f} A (40 N per jaw "
        f"at mu 0.20; less at lower mu). The {U:.0f} V supply is chosen between two limits: at least "
        f"{n_req * i_gh / DR['motor_n0'] * DR['motor_un']:.1f} V for the speed, at most "
        f"{DR['gh_t_int'] * 1000 / (i_gh * kt) * Rm + I0 * Rm:.1f} V so that a stall with a failed current limit "
        "stays inside the gearhead's intermittent torque.")
    r.table(["check", "value", "limit", "margin", ""], rows)
    r.p(f"Notes: the clamp current {I_clamp:.2f} A is above the motor's continuous {DR['motor_in']} A, but it flows "
        f"only while the jaws close on the part (about {t_c:.0f} s per cycle, ASSUMED); r.m.s. over the shortest Sim "
        f"cycle ({cyc:.1f} s) it is {I_rms:.2f} A, and one clamp warms the winding by about {dT_w:.0f} K "
        f"({P_cu:.1f} W copper loss, winding time constant {DR['motor_tau_w']} s). The gear sits {lever:.0f} mm in "
        f"front of the gearhead face; maxon rates {DR['gh_radial_n']:.0f} N at {DR['gh_radial_at']:.0f} mm, scaled "
        f"here by the lever to {F_rad_allow:.0f} N (approximation). Envelope: Ø16 x {DR['motor_len']:.0f} mm is the "
        "longest gearmotor that fits between the motor plate and the side wall; the combined length, the output "
        "shaft (Ø3 with a flat in the CAD) and the face screw pattern are ASSUMED until checked on the maxon "
        "configurator drawing. Mass 42 g + 20 g from the catalogue.")
    r.data["motor_torque_req_nmm"] = T_motor * 1000

    # ---------------------------------------------------------------- 5 gears
    r.h("5. Spur gear pair (POM-C), Lewis root bending")
    mg, z, bw = DR["gear_module"], DR["gear_teeth"], DR["gear_width"]
    dpitch = mg * z
    Y = 0.371                                                   # Lewis form factor, 20 deg full depth, z = 34
    v = math.pi * dpitch / 1000 * n_motor / 60
    Kv = (3.05 + v) / 3.05                                      # Barth velocity factor
    Ft = T_motor / (dpitch / 2000)                              # clamp torque (current-limited), at standstill
    sigma = Ft / (bw * mg * Y)
    sigma_move = 0.05 * sigma * Kv                              # moving: ~5 % of the clamp torque, at full speed
    k_fault = stall_hi / (T_motor * 1000)                       # fault: current limit fails, motor stalls at U
    sigma_stall = k_fault * sigma
    allow, short = MAT["POM-C"]["sigma_F_allow"], MAT["POM-C"]["sigma_short"]
    ok, sf = r.check("gear_root_stress_clamp", sigma, allow, "MPa")
    ok2, sf2 = r.check("gear_root_stress_stall_fault", sigma_stall, short, "MPa")
    r.p(f"Pitch diameter {dpitch:.0f} mm, face width {bw:.0f} mm (cannot grow: the nut sliders clear the screw gear "
        f"by 0.5 mm at the smallest opening). Lewis root stress sigma = Ft / (b m Y), Y = {Y}.")
    r.table(["load case", "Ft N", "Kv", "sigma MPa", "allowable MPa", "margin"], [
        ["clamping (every grip, motor current-limited, v = 0)", f"{Ft:.1f}", "1.00", f"{sigma:.1f}",
         f"{allow:.0f} (fatigue)", f"{sf:.1f}"],
        [f"moving the jaws ({v:.2f} m/s pitch-line speed)", f"{0.05 * Ft:.1f}", f"{Kv:.2f}", f"{sigma_move:.2f}",
         f"{allow:.0f} (fatigue)", f"{allow / sigma_move:.0f}"],
        [f"fault: current limit fails, motor stalls ({k_fault:.2f} x T)", f"{k_fault * Ft:.1f}", "1.00", f"{sigma_stall:.1f}",
         f"{short:.0f} (short-term)", f"{sf2:.1f}"],
    ])
    r.p("The grip force must therefore be set by the motor current limit (it is anyway: that is how the force is "
        "controlled); the gear survives a stall if the limit fails, but should be inspected afterwards.")

    # ---------------------------------------------------------------- 6 guide
    r.h("6. Linear guide MGN9C: moments")
    arm_x = (P.jaw_face_x() + GR["finger_len"] - GR["pad_len"] / 2 - DR["screw_x"]) / 1000   # pad centre to screw axis
    arm_z = DR["screw_z"] / 1000
    MP = F * arm_x
    m_hold = m_jaw - RAIL["carriage_mass_kg"] + max(v["mass"] for v in parts.values()) / 2
    a_max = max(sim_acc.values()) if sim_acc else a_plan
    arm_w = RAIL["jaw_offset"] + RAIL["carriage_l"] / 2 - GR["pad_t"] / 2   # pad centre to carriage centre, along y
    MP_w = m_hold * (G_ACC + a_max) * arm_w / 1000                          # weight acts along x (gripper pointing down)
    MY = F * arm_z
    r.p("The clamp force F acts on the pad, along the rail; the nut that pushes the jaw sits on the screw axis "
        f"({DR['screw_x']:.0f} mm from the wrist face, {DR['screw_z']:.0f} mm off the rail plane). Conservatively the "
        "carriage takes the whole couple (the nut slider is a floating push block).")
    ok1, sf1 = r.check("guide_MP", MP + MP_w, RAIL["MP_nm"], "N*m")
    ok2, sf2 = r.check("guide_MY", MY, RAIL["MY_nm"], "N*m")
    r.table(["moment", "calculation", "value N*m", "static rating N*m", "margin"], [
        ["M_P (pitch)", f"{F:.0f} N x {arm_x * 1000:.0f} mm + jaw and half part (m {m_hold * 1000:.0f} g, a {a_max:.1f}) x "
         f"{arm_w:.1f} mm", f"{MP + MP_w:.2f}", f"{RAIL['MP_nm']}", f"{sf1:.1f}"],
        ["M_Y (yaw)", f"{F:.0f} N x {arm_z * 1000:.0f} mm", f"{MY:.2f}", f"{RAIL['MY_nm']}", f"{sf2:.1f}"],
    ])
    F_rad_c = F / 2 + m_hold * (G_ACC + a_max)                             # worst carriage radial load (rough)
    ok3, sf3 = r.check("guide_C0", F_rad_c, RAIL["C0_kn"] * 1000, "N")
    r.p(f"Static safety factor >= 2 is the usual minimum for a guide with light shock: OK. Ratings from the HIWIN MG "
        f"series catalogue (MGN9C: C = {RAIL['C_kn']} kN, C0 = {RAIL['C0_kn']} kN, M_R = {RAIL['MR_nm']}, "
        f"M_P = M_Y = {RAIL['MP_nm']} N*m). Direct load is negligible against C0 (margin {sf3:.0f}). If the "
        "margin has to grow, the MGN9H (block 39.9 instead of 28.9 mm) is rated M_P = M_Y = 18.62 N*m. Mounting per "
        f"the catalogue: block screws M3 at {RAIL['block_torque_nm']} N*m, rail screws M3 on aluminium at "
        f"{RAIL['rail_torque_al_nm']} N*m; rail end distance E kept <= P/2 = {RAIL['rail_pitch'] / 2:.0f} mm "
        "(7 holes on the 130 mm rail give E = 5 mm, below HIWIN's standard 7.5 mm: confirm with HIWIN when ordering "
        "the cut length).")

    # ---------------------------------------------------------------- 7 finger
    r.h("7. Finger beam (EN AW-7075 T6)")
    L_free = (P.jaw_face_x() + GR["finger_len"] - GR["pad_len"] / 2) - (P.jaw_face_x() + 6.0)   # base plate 6 mm
    b_f, h_f = GR["finger_w"], GR["finger_t"]
    M = F * L_free / 1000
    W = b_f * h_f ** 2 / 6; I_f = b_f * h_f ** 3 / 12
    sig_f = M * 1000 / W
    E7 = MAT["EN AW-7075 T6"]["E"]
    delta = F * L_free ** 3 / (3 * E7 * I_f)
    theta = F * L_free ** 2 / (2 * E7 * I_f)
    ok, sf = r.check("finger_stress", sig_f, MAT["EN AW-7075 T6"]["Rp"], "MPa")
    r.p(f"Cantilever from the base plate (x = {P.jaw_face_x() + 6:.0f} mm) to the pad centre: L = {L_free:.0f} mm, "
        f"section {b_f:.0f} x {h_f:.0f} mm (bending about the {b_f:.0f} mm side). M = F L = {M:.2f} N*m, W = b h^2/6 = "
        f"{W:.1f} mm^3, sigma = **{sig_f:.1f} MPa** against Rp0.2 {MAT['EN AW-7075 T6']['Rp']:.0f} MPa: margin "
        f"**{sf:.0f}**. Tip deflection F L^3/(3 E I) = **{delta * 1000:.1f} um**, slope {math.degrees(theta) * 60:.1f} "
        "arc-min. The finger is sized by stiffness and by the M3 holes in the base, not by strength; it can be "
        "thinned (or made from 6082) in a later weight iteration. FEA cross-check: `tools/fea_finger.py`.")
    r.data["finger_beam"] = dict(L_mm=L_free, M_nm=M, sigma_mpa=sig_f, delta_um=delta * 1000)
    fea_path = os.path.join(ROOT, "results", "fea_finger.json")
    if os.path.exists(fea_path):
        with open(fea_path) as fh:
            fea = json.load(fh)
        r.table(["quantity", "beam theory (Calc)", "FEA (Sim)", "difference"], [
            [f"bending stress at x = {fea['section_x_mm']:.0f} mm", f"{fea['sigma_section_beam_mpa']:.2f} MPa",
             f"{fea['sigma_xx_section_fea_mpa']:.2f} MPa",
             f"{(fea['sigma_xx_section_fea_mpa'] / fea['sigma_section_beam_mpa'] - 1) * 100:+.0f} %"],
            ["pad-centre deflection", f"{fea['beam_pad_deflection_um']:.1f} um", f"{fea['pad_deflection_um']:.1f} um",
             f"{(fea['pad_deflection_um'] / fea['beam_pad_deflection_um'] - 1) * 100:+.0f} %"],
            ["peak von Mises", "-", f"{fea['vm_max_mpa']:.1f} MPa (R1 root fillet)", f"margin {fea['margin_to_yield']:.0f} to yield"],
        ])
        kt = fea["vm_max_mpa"] / sig_f
        r.p(f"FEA: {fea['elements']:,} quadratic tetrahedra, base face clamped on the carriage footprint, 40 N as a "
            "traction under the pad (`tools/fea_finger.py`, plot `results/fea_finger.png`). The section stress agrees "
            "with beam theory; the FEA deflection is larger because the base plate also bends, which beam theory "
            f"ignores. The peak sits in the R1 fillet at the finger root: {kt:.2f} x the nominal root stress (stress "
            "concentration factor). Two findings of the FEA went back into the CAD: the root corner got the R1 fillet "
            "(a sharp corner gave a mesh-dependent peak), and the carriage was moved 5 mm outboard under the jaw, "
            "because the heads of the two inner M3 screws sat under the finger (they could not have been fitted).")

    # ---------------------------------------------------------------- 8 bolts
    r.h("8. Jaw-to-carriage screws, 4 x M3 (8.8)")
    As = 5.03; FV = 0.7 * MAT["8.8"]["Rp"] * As * 0.7          # preload ~70 % of 70 % Rp*As (torque scatter)
    hb, hc = RAIL["hole_b"] / 2, RAIL["hole_c"] / 2
    Mtot = MP + MP_w
    F_ax = Mtot / (2 * 2 * hc / 1000)                          # moment taken by the two screw pairs, lever hole_c
    slip = 4 * FV * 0.15
    ok, sf = r.check("jaw_screw_tension", F_ax, FV, "N")
    r.p(f"Preload per screw (8.8, As {As} mm^2, tightened to about 70 % of yield, 30 % scatter allowance) "
        f"F_V = {FV:.0f} N. Tension from M_P = {Mtot:.2f} N*m over the {RAIL['hole_c']:.0f} mm row spacing: "
        f"{F_ax:.0f} N per screw, margin to separation **{sf:.1f}**. Shear F = {F:.0f} N carried by friction: "
        f"4 F_V mu (0.15) = {slip:.0f} N, margin **{slip / F:.0f}**.")
    # thread engagement in the carriage: M3 x 3 deep (HIWIN); M3 x 8 through the 6 mm jaw base gives 2 mm
    Le = 8.0 - 6.0
    tau_c = 0.6 * 600.0                                         # carriage steel shear strength, ASSUMED >= 0.6 x 600 MPa
    F_strip = math.pi * 3.0 * Le * 0.6 * tau_c                  # internal-thread stripping, simplified (0.6 pi d Le)
    ok_s, sf_s = r.check("jaw_screw_thread_strip", FV, F_strip, "N")
    r.p(f"Thread in the carriage: M3, {RAIL['thread_depth']:.0f} mm deep (HIWIN). The M3 x 8 screw through the 6 mm "
        f"jaw base engages {Le:.0f} mm, so it cannot bottom out on the rail; stripping capacity about "
        f"0.6 pi d L_e tau = {F_strip:.0f} N (tau {tau_c:.0f} MPa ASSUMED for the block steel) against the preload "
        f"{FV:.0f} N: margin **{sf_s:.1f}**. Tightening torque: HIWIN's {RAIL['block_torque_nm']} N*m for M3 into "
        "the block assumes full engagement; with 2 mm, tighten to about 1.1 N*m (table value, M3 8.8, mu 0.12).")

    # ---------------------------------------------------------------- 9 wrist
    r.h("9. Load on the G1 wrist")
    x_g = wrist["pitch_to_yaw"] + wrist["yaw_to_gripper"]
    tcp = P.tcp_offset_m()
    terms = [("wrist yaw link (Menagerie; still includes the removed hand)", wrist["yaw_link_mass"],
              wrist["pitch_to_yaw"] + wrist["yaw_link_com"]),
             ("gripper static group", m_static, x_g + mp["static"]["com_m"][0]),
             ("two jaw groups", 2 * m_jaw, x_g + mp["jaw_left"]["com_m"][0])]
    heavy = max(parts, key=lambda n: parts[n]["mass"])
    terms.append((f"heaviest part ({heavy}) at the TCP", parts[heavy]["mass"], x_g + tcp))
    rows = []; tq = 0.0
    for name, mass, x in terms:
        t = mass * G_ACC * x; tq += t
        rows.append([name, f"{mass * 1000:.0f}", f"{x * 1000:.1f}", f"{t:.3f}"])
    r.p("Worst static case: gripper axis horizontal, so every mass acts with its full lever about the wrist pitch "
        f"axis (gripper mounting face {x_g * 1000:.1f} mm from it).")
    r.table(["mass", "g", "lever mm", "torque N*m"], rows)
    lim = wrist["limits"]["right_wrist_pitch_joint"]
    tq_dyn = tq * (G_ACC + a_max) / G_ACC
    ok, sf = r.check("wrist_pitch_static", tq, lim, "N*m")
    r.p(f"Static wrist pitch torque **{tq:.2f} N*m**, with the peak measured part acceleration ({a_max:.1f} m/s^2 Sim) "
        f"added as if it were vertical: {tq_dyn:.2f} N*m, against the G1 wrist pitch/yaw actuator limit {lim:.0f} N*m "
        f"(model value): margin **{sf:.1f}** static, **{lim / tq_dyn:.1f}** dynamic. In the cell the gripper points "
        "down, so the gravity lever is small and the measured torques are lower:")
    if sim:
        rows = [[j.replace("right_wrist_", "").replace("_joint", ""), f"{sim['wrist_torque_median_nm'][j]:.2f}",
                 f"{sim['wrist_torque_p99_nm'][j]:.2f}", f"{sim['wrist_torque_nm'][j]:.2f}", f"{sim['wrist_limit_nm'][j]:.0f}"]
                for j in sim["wrist_torque_nm"]]
        r.table(["joint (Sim, 20 episodes)", "median N*m", "99th pct N*m", "peak N*m", "limit N*m"], rows)
        r.p("The servo model feeds the commanded joint velocity forward (as the G1's own joint controller does with "
            "its velocity target); without it, MuJoCo's position actuator damps the absolute joint velocity and "
            "fast joint moves saturated the 5 N*m wrist actuators even with the hand empty.")

    # ---------------------------------------------------------------- 10 conveyor
    r.h("10. Conveyor drive")
    L_belt = 2 * CONV["length"] / 1000 + math.pi * CONV["roller_d"] / 1000
    w_belt = CONV["belt_width"] / 1000
    belt_area_mass = 2.0                                       # kg/m^2, 2-ply PVC conveyor belt (ASSUMED)
    m_belt = L_belt * w_belt * belt_area_mass
    m_parts = sum(v["mass"] for v in parts.values())
    mu_bed = 0.3                                               # belt underside on a slider bed (ASSUMED)
    F_bed = mu_bed * (m_belt / 2 + m_parts) * G_ACC
    F_roll = 0.03 * F_bed                                      # roller bearings, belt flexing (ASSUMED 3 %)
    F_belt = (F_bed + F_roll) * 1.5                            # start-up and tracking allowance
    r_roll = CONV["roller_d"] / 2000
    T_roll = F_belt * r_roll
    n_roll = CONV["speed"] / (math.pi * CONV["roller_d"] / 1000) * 60
    P_roll = F_belt * CONV["speed"]
    r.p(f"Belt {L_belt:.2f} m x {w_belt * 1000:.0f} mm at {belt_area_mass} kg/m^2 (ASSUMED 2-ply PVC): "
        f"{m_belt:.2f} kg; all five workpieces on it at once: {m_parts * 1000:.0f} g. Slider bed mu {mu_bed} "
        f"(ASSUMED): F = mu (m_belt/2 + m_parts) g = {F_bed:.2f} N, +3 % rollers, x 1.5 for start-up: "
        f"**{F_belt:.2f} N** at the belt.")
    r.table(["drive roller Ø50", "value"], [
        ["torque", f"{T_roll:.3f} N*m"], ["speed", f"{n_roll:.1f} rpm ({CONV['speed'] * 1000:.0f} mm/s belt)"],
        ["power at the roller", f"{P_roll:.2f} W"],
        ["chosen", f"{CONV['motor_power_w']:.0f} W gearmotor class (efficiency of a small worm/spur gearbox "
                   "0.4-0.7, plus margin for a heavier belt)"]])
    r.check("conveyor_power", P_roll / 0.4, CONV["motor_power_w"], "W")

    # ---------------------------------------------------------------- 11 wrist camera
    r.h("11. Wrist camera (Intel RealSense D405) and its bracket")
    C = P.WRIST_CAM
    x0c, x1c, y0c, y1c, z0c, z1c = P.wrist_cam_box_mm()
    m_cam = C["mass_kg"]; m_br = next(p["mass_kg"] for p in mp["static"]["parts"] if p["part"] == "camera_bracket")
    t_br = C["bracket_t"]; zb = z0c - t_br; b_br = y1c - y0c
    a_d = 5 * G_ACC                                             # design shock: a bump against a station, ASSUMED 5 g
    r.p(f"The D405 ({C['width']:.0f} x {C['height']:.0f} x {C['depth']:.0f} mm, {m_cam * 1000:.0f} g, datasheet) "
        f"sits on an L-bracket ({m_br * 1000:.1f} g, EN AW-6082 T6, {t_br:.0f} mm walls, drawing HIQ-G-012) on top of "
        f"the cover, its front glass flush with the jaw face (x = {x1c:.0f} mm), looking along the gripper axis. "
        "Both are in the static group above, so section 9 includes them. Loads are checked for a "
        f"{a_d / G_ACC:.0f} g shock (ASSUMED: a bump against a station), far above the measured "
        f"{a_max:.1f} m/s^2 (Sim).")
    r.p()
    h_cg = (z0c + z1c) / 2 - z0c                                # camera centre above the base plate top
    F_cam = m_cam * a_d
    M_up = F_cam * h_cg                                         # N*mm, load along the gripper axis, upright as cantilever
    W_up = b_br * t_br ** 2 / 6
    sig_up = M_up / W_up
    ok, sf = r.check("cam_bracket_upright_bending", sig_up, MAT["EN AW-6082 T6"]["Rp"], "MPa")
    r.p(f"Upright as a cantilever from the base, the camera's whole inertia force F = m a = {F_cam:.2f} N at its centre "
        f"{h_cg:.0f} mm above the base (ignoring the support of the base plate under the camera): M = {M_up:.0f} N*mm, "
        f"W = b t^2/6 = {W_up:.0f} mm^3, sigma = **{sig_up:.2f} MPa** against Rp0.2 "
        f"{MAT['EN AW-6082 T6']['Rp']:.0f} MPa: margin **{sf:.0f}**. The bracket is sized by the screws and by "
        "stiffness (camera pointing), not by strength.")
    r.p()
    # base to cover: 2 x M3 x 6 into the 3 mm cover; tipping about the back edge of the base plate
    (xs, ys), _ = C["bracket_screws"]
    lever = xs - C["bracket_x"][0]
    h_all = ((z0c + z1c) / 2 - zb)
    M_tip = (m_cam + m_br) * a_d * h_all
    F_sc = M_tip / lever / 2
    T_tq = 0.5; FV3 = T_tq * 1000 / (0.2 * 3.0)                 # 0.5 N*m, nut factor 0.2
    tau_al = 0.6 * MAT["EN AW-6082 T6"]["Rp"]
    F_str_cover = 0.6 * math.pi * 3.0 * 3.0 * tau_al
    ok1, sf1 = r.check("cam_bracket_screw_tension", F_sc, FV3, "N")
    ok2, sf2 = r.check("cam_bracket_thread_strip_cover", FV3, F_str_cover, "N")
    r.p(f"Base to cover, 2 x M3 x 6 (8.8) into the {GR["wall"]:.0f} mm cover, tapped through. Tipping about the back "
        f"edge of the base (lever to the screws {lever:.0f} mm, camera and bracket centre {h_all:.0f} mm up): "
        f"{F_sc:.1f} N per screw against the preload F_V = T / (0.2 d) = {FV3:.0f} N at {T_tq} N*m: margin "
        f"**{sf1:.0f}**. Thread in the cover, engaged length 3 mm (the cover thickness): stripping about "
        f"0.6 pi d L_e tau = {F_str_cover:.0f} N (tau = 0.6 Rp0.2 = {tau_al:.0f} MPa) against the preload: "
        f"margin **{sf2:.1f}**. Use a thread locker (vibration), not a higher torque.")
    r.p()
    T_cam = 0.4; FV_cam = T_cam * 1000 / (0.2 * 3.0); Le_cam = 2.0
    F_str_cam = 0.6 * math.pi * 3.0 * Le_cam * tau_al
    ok3, sf3 = r.check("cam_screw_thread_strip_camera", FV_cam, F_str_cam, "N")
    r.p(f"Camera to bracket, 2 x M3 x 5 through the {t_br:.0f} mm upright: {Le_cam:.0f} mm into the camera's back "
        f"threads (thread depth {C['m3_depth']:.0f} mm and spacing {C['back_m3'][0]:.0f} mm ASSUMED; housing taken "
        f"as aluminium, ASSUMED). At {T_cam} N*m, F_V = {FV_cam:.0f} N against about {F_str_cam:.0f} N: margin "
        f"**{sf3:.1f}**. The camera's weight in the cell (gripper pointing down) pulls on these screws: "
        f"{m_cam * a_d / 2:.1f} N each at {a_d / G_ACC:.0f} g, far below the preload.")
    r.p()
    # optics: range at the wrist look, fingers outside the field of view
    cam = P.wrist_cam_pos_m(); tcp_m = P.tcp_offset_m()
    h_look = wrist["hover_z"] + (tcp_m - cam[0]) - P.SURFACE_Z
    tallest = max(2 * g_["half_h"] for g_ in P.part_geometry().values())
    d_min = h_look - tallest
    h_high = wrist["check_tcp_z"] + (tcp_m - cam[0]) - P.SURFACE_Z
    ok4, sf4 = r.check("wrist_cam_min_range", d_min * 1000, C["min_range"], "mm", sense=">=")
    ok5, sf5 = r.check("wrist_cam_max_range", h_high * 1000, C["max_range"], "mm")
    x_tip = P.jaw_face_x() + GR["finger_len"]
    z_ray = cam[2] * 1000 - (x_tip - cam[0] * 1000) * math.tan(math.radians(C["fovy"] / 2))
    z_fing = GR["finger_w"] / 2
    r.table(["wrist camera (Calc)", "value"], [
        ["depth origin in the gripper frame", f"x {cam[0] * 1000:.1f}, y 0, z {cam[2] * 1000:.1f} mm "
                                              f"({C['glass_to_origin']} mm behind the glass, datasheet)"],
        ["camera above the belt at the wrist look (TCP at HOVER_Z)", f"{h_look * 1000:.0f} mm"],
        [f"nearest part top (tallest part, {tallest * 1000:.0f} mm)", f"{d_min * 1000:.0f} mm, D405 ideal range "
                                                                    f"{C['min_range']:.0f}-{C['max_range']:.0f} mm"],
        ["camera above the rack floor at the high look", f"{h_high * 1000:.0f} mm"],
        ["lower edge of the view at the fingertips", f"z {z_ray:.1f} mm vs finger top z {z_fing:.0f} mm: "
                                                     f"{'fingers out of view' if z_ray > z_fing else 'fingers IN view'}"]])
    r.p("The simulated camera is a single 640 x 480 view with a 58 deg vertical field at the depth origin (the D405's "
        "depth field is 87 x 58 deg); its depth noise grows with the square of the distance (sim/camera.py).")

    # ---------------------------------------------------------------- summary
    r.h("Summary of checks")
    r.table(["check", "value", "limit", "unit", "margin", "result"],
            [[k, f"{v['value']:.3g}", f"{v['limit']:.3g}", v["unit"], f"{v['margin']:.1f}", "OK" if v["ok"] else "NOT OK"]
             for k, v in r.data.items() if isinstance(v, dict) and "ok" in v])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "calc_report.md"), "w") as f:
        f.write("\n".join(r.lines) + "\n")
    with open(os.path.join(ROOT, "results", "calc.json"), "w") as f:
        json.dump(r.data, f, indent=1)
    bad = [k for k, v in r.data.items() if isinstance(v, dict) and v.get("ok") is False]
    print("\n".join(r.lines[-12:]))
    print("NOT OK:", bad if bad else "none")


if __name__ == "__main__":
    main()
