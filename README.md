# HumanoidIQ: parallel gripper for a Unitree G1

Mechanical design of a two-finger parallel gripper that replaces the hand on the right wrist of a Unitree G1
humanoid. The robot uses it to pick machine parts off a conveyor and sort them into a rack. The design is fully
scripted: one parameter file drives the CAD, the calculations, the FEA, the interference check, the bill of materials
and the 2D drawings.

This repository holds the design part of the HumanoidIQ project. The MuJoCo simulation of the robot cell will be
published separately.

> Every number below is either **Calc** (hand calculation from the CAD and catalogue data) or **Sim** (simulation:
> FEA or MuJoCo). Nothing has been built or measured on hardware.

![Gripper assembly drawing](docs/images/gripper_assembly.png)

## The gripper

| | |
|---|---|
| Stroke | 6 to 60 mm opening between the pads |
| Clamp force | 40 N per jaw, set by the motor current limit |
| Jaw speed | 60 mm/s per jaw |
| Drive | maxon DCX 16 L + GPX 16 3.9:1 gearmotor, 1:1 POM spur gears, Tr8x1.5 lead screw with right- and left-hand threads, bronze nuts |
| Holding | Self-locking lead screw: the grip holds with the motor switched off |
| Guide | HIWIN MGN9 rail with two MGN9C carriages |
| Size | 134 x 56 mm, wrist face to fingertips 115 mm |
| Mass | 580 g (CAD), 613 g including fasteners (BOM) |

One lead screw with opposite threads on each half moves both jaws symmetrically. Each jaw sits on its own carriage. A
bronze nut slider pushes the jaw through a slot in the housing wall, and the carriages take the jaw moments.

## Results

**Calculations: all 24 checks pass** ([full report](results/calc_report.md))

| Check | Value | Limit | Margin |
|---|---|---|---|
| Grip force needed, worst part (gear at its Sim peak acceleration), oily pads (mu 0.1), safety factor 2 | 25.3 N | 40 N | 1.6 |
| Gear root stress, every grip (Lewis) | 10.8 MPa | 20 MPa | 1.8 |
| Gear root stress, stall if the current limit fails | 30.8 MPa | 60 MPa | 1.9 |
| Gearmotor stall torque at 15 V | 219 N*mm | >= 171 N*mm | 1.3 |
| Gearmotor stall vs. gearhead intermittent torque | 243 N*mm | 250 N*mm | 1.03 |
| Guide pitch moment M_P (MGN9C) | 2.61 N*m | 7.35 N*m | 2.8 |
| Jaw screws: thread stripping in the carriage | 1.58 kN | 4.07 kN | 2.6 |
| Load on the G1 wrist pitch joint, static | 1.33 N*m | 5 N*m | 3.7 |

**FEA of the jaw** (Sim, [script](tools/fea_finger.py)). The model has 57,787 quadratic tetrahedra, with 40 N applied
on the pad. Peak von Mises stress is 11.9 MPa in the R1 root fillet, a margin of 36 to yield. Pad deflection is
13.9 um against 11.8 um from beam theory; the difference is because the base plate also bends. The FEA changed the
design twice: the root fillet was added, and the carriages moved 5 mm outboard so the jaw screws could be fitted.

![FEA of the jaw](results/fea_finger.png)

**Interference check** ([result](results/interference.txt)). All 19 parts are checked in pairs at both ends of the
stroke. No clashes; the only overlap is the intended press fit of the gear on the lead screw.

**Drawings** ([all sheets](docs/drawings/gripper_drawings.pdf)). The set has an assembly drawing with BOM and 9 part
drawings in first-angle projection, toleranced to ISO 2768-mK, with hole tables, materials and masses.
**BOM**: [docs/bom.md](docs/bom.md), 25 items.

## Bought parts and assumptions

Values are checked against maker data where it is public. Anything not yet confirmed is marked ASSUMED on the drawings
and in the report.

| Item | Status | Source |
|---|---|---|
| MGN9C carriage ratings, MGN9 rail | Confirmed: C0 2.55 kN, M_P = M_Y 7.35 N*m, M_R 11.76 N*m, M3 x 3 mm thread, screw torques | [HIWIN MG series catalogue](https://s3.amazonaws.com/www.motionusa.com/hiwin/2025/MG%20Series-2025.pdf) |
| Rail end distance | 5 mm on the 130 mm rail, below HIWIN's standard 7.5 mm: confirm with HIWIN when ordering | same |
| Motor | Confirmed electrical data (stall torque, speed, resistance, current) and mass | [maxon DCX 16 L](https://www.maxongroup.com/medias/sys_master/root/9394602016798/Cataloge-Page-EN-108.pdf) |
| Gearhead | Confirmed ratio, torque limits, efficiency, mass | [maxon GPX 16](https://www.maxongroup.com/medias/sys_master/root/9406695374878/Cataloge-Page-EN-381.pdf) |
| Gearmotor length, output shaft, face screws | ASSUMED: check on the maxon configurator drawing (the CAD reserves 54 mm) | - |
| G1 wrist flange holes | ASSUMED: Unitree publishes no wrist flange drawing | - |
| POM gear allowable stress | ASSUMED (20 MPa fatigue, 60 MPa short-term): replace with VDI 2736 or the gear supplier's data | - |

Open design point: the 15 V supply sits in a narrow window, at least 14.7 V for the jaw speed and at most 15.4 V to
protect the gearhead in a stall. Lowering the jaw speed to 50 mm/s would widen it.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run python cad/build.py                 # CAD -> cad/step/*.step and cad/mass_properties.json
uv run python tools/check_interference.py  # -> results/interference.txt
uv run python tools/fea_finger.py          # -> results/fea_finger.json, .png
uv run python tools/calc.py                # -> results/calc_report.md, calc.json
uv run python tools/bom.py                 # -> docs/bom.md, bom.csv
uv run python tools/drawings.py            # -> docs/drawings/*.pdf
```

Change a dimension in `cad/params.py` and rerun the chain. Some calc inputs come from the simulation, which is not in
this repository: the robot's wrist data, the measured accelerations and the trial results. They are saved in
`results/calc_inputs.json`, `results/sim_loads.json` and `results/pick_place_ground_truth.*`.

## Layout

```
cad/params.py      every dimension and design value
cad/gripper.py     gripper parts (build123d)
cad/build.py       builds all parts, exports STEP and STL, writes the masses
tools/             calc, FEA, interference check, BOM, drawings
docs/              drawings (PDF) and BOM
results/           calc report, FEA, interference result, saved simulation inputs
```

## License

MIT, see [LICENSE](LICENSE). Catalogue data of bought parts (HIWIN, maxon) belongs to their makers and is cited, not
redistributed.
