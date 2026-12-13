# HumanoidIQ: Unitree G1 pick-and-place cell with its own gripper

A Unitree G1 humanoid in MuJoCo picks machine parts off a conveyor and sorts them into a storage rack, using a
two-finger parallel gripper designed for its right wrist. The design is fully scripted: one parameter file drives the
CAD, the calculations, the FEA, the interference check, the bill of materials, the 2D drawings and the simulation
scene.

This is milestone 1 of HumanoidIQ: the mechanical design and conventional pick-and-place with known part poses.
Later milestones add camera-based part detection, defect inspection and learned recovery.

> Every number below is either **Calc** (hand calculation from the CAD and catalogue data) or **Sim** (simulation:
> FEA or MuJoCo). Nothing has been built or measured on hardware.

![Pick-and-place in the simulation](docs/images/pick_place.gif)

Full demo video (1:25, design and one complete episode):
[Milestone 1 release](https://github.com/Das2905/HumanoidIQ-Industrial-Autonomous-Robotics/releases/tag/milestone-1).

## Simulation results (Sim)

500 episodes, each with the five parts (gear, bearing, shaft, bolt, housing) once in random order, so 2500 attempts.
Part poses come from the simulator (ground truth). Success means the part rests inside its own rack compartment.
([full result](results/pick_place_ground_truth.txt))

| | |
|---|---|
| Parts placed | 2500 / 2500 (95 % Wilson interval 99.8 to 100 %) |
| Placement error, part centre to compartment centre | median 0.9 mm, 95th percentile 2.9 mm, max 5.6 mm |
| Robot cycle time per part (belt stopped to back at ready) | median 8.60 s |
| Peak torque on the G1 wrist joints (roll / pitch / yaw) | 1.06 / 0.77 / 1.06 N*m, limits 25 / 5 / 5 N*m ([loads](results/sim_loads.json)) |
| Peak clamp force per pad | 40.3 N (set: 40 N) |

How it works: the legs are fixed (pelvis welded at standing height), and the robot moves its waist (3 joints) and
right arm (7 joints). A light barrier stops the belt, then grasp planning picks the finger angle and height and
checks the inverse kinematics for collisions. The arm makes straight-line moves above, down, close, lift, over the
compartment, down, open. The gripper closes until it reaches 40 N, the force limit. Joint servos are position
actuators with velocity feed-forward. The 100 % rate is for ground-truth poses; camera-based poses come in the next
milestone.

## The gripper

![Gripper assembly drawing](docs/images/gripper_assembly.png)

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

## Design results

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

Simulation (run `cad/build.py` first: it writes the meshes the scene uses):

```sh
uv run python sim/scene.py                        # builds and checks the scene
uv run python tools/run_trials.py --episodes 500  # -> results/pick_place_ground_truth.*  (about 6 min on 8 cores)
uv run python tools/sim_loads.py                  # -> results/sim_loads.json
uv run python tools/reachability.py               # -> results/reachability.*
uv run python tools/make_demo.py                  # -> out/demo_milestone1.mp4
```

Change a dimension in `cad/params.py` and rerun the chain. The calc reads the robot data from the simulation scene
and the measured loads and trial results from `results/`. `results/calc_inputs.json` holds the robot data, so the
calc also runs without `sim/`.

## Layout

```
cad/params.py      every dimension and design value
cad/gripper.py     gripper parts (build123d)
cad/build.py       builds all parts (gripper and workstation), exports STEP and STL, writes the masses
sim/               MuJoCo scene, G1 setup, IK, cell controller, pick-and-place task
tools/             calc, FEA, interference check, BOM, drawings, trials, loads, reachability, demo video
docs/              drawings (PDF), BOM, README images
results/           calc report, FEA, interference, trials, simulation loads, reachability
thirdparty/        Unitree G1 model from MuJoCo Menagerie (g1.xml and its meshes only)
```

## License

MIT, see [LICENSE](LICENSE). The Unitree G1 model in `thirdparty/unitree_g1` is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) under its own BSD-3-Clause
license (`thirdparty/unitree_g1/LICENSE`). Catalogue data of bought parts (HIWIN, maxon) belongs to their makers and is
cited, not redistributed.
