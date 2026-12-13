# HumanoidIQ: Unitree G1 pick-and-place cell with its own gripper

A Unitree G1 humanoid in MuJoCo picks machine parts off a conveyor and sorts them into a storage rack, using a
two-finger parallel gripper designed for its right wrist. The design is fully scripted: one parameter file drives the
CAD, the calculations, the FEA, the interference check, the bill of materials, the 2D drawings and the simulation
scene.

Milestone 1 covers the mechanical design and conventional pick-and-place with known part poses. Phase 4 adds
cameras: a small trained network finds and identifies each part in the head-camera image, and a second look with the
wrist camera corrects the position before the grasp. Phase 5 adds defect inspection: the same wrist-camera look
checks each part, and defective parts go to the reject bin. Learned grasping (SAC) and recovery from failures are in
progress.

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
actuators with velocity feed-forward. The 100 % rate is for ground-truth poses; with cameras see below.

## Phase 4: finding the parts with cameras (Sim)

The robot no longer gets part poses from the simulator. It sees them with two simulated RGB-D cameras:

| Camera | Model | Resolution, field of view | Depth noise (1 sigma) | Calibration error (1 sigma) |
|---|---|---|---|---|
| Head | D435-like | 1280 x 720, 42.5 deg vertical | 2 mm at 1 m, grows with distance squared | 1 mm, 0.25 deg |
| Wrist | D405-like | 640 x 480, 58 deg vertical | 20 mm at 1 m (about 1 mm at 0.2 m) | 0.5 mm, 0.25 deg |

Every robot in the trials draws its own calibration error, as a real robot would have.

**PartNet** is a small PyTorch network (1.08 M parameters). It takes a 128 x 128 crop of the head image around the belt
stop, as colour plus height above the belt. It returns the part type, the centre (heatmap) and the heading. It is
trained only on synthetic images rendered in MuJoCo (`tools/make_vision_data.py`, 12,000 images) with random lights,
part and belt colours, robot posture, calibration error and depth noise. Training takes 15 min on an M4 MacBook Air
(`tools/train_vision.py`).

On 1000 held-out images ([offline test](results/vision_offline.txt)):

| | |
|---|---|
| Part type correct | 100 % (no confusions between the 5 types) |
| Centre error on the belt | median 3.9 mm, 95th percentile 8.4 mm |
| ...of that, the head camera's calibration alone | median 3.95 mm, 95th percentile 8.5 mm |
| Heading error, long parts | median 0.9 deg, 95th percentile 2.5 deg |

The network is as accurate as the head camera's calibration allows. Some 6-10 mm errors are larger than the finger
clearance, so a finger can land in the bore of a bearing or gear. The fix is a **second look with the wrist camera**
from the hover pose above the part. It measures the footprint from depth and corrects the position (and the heading
of long parts) before the descent. For long parts one end can fall outside the wrist image, so the refiner trusts the
end in view and adds half the CAD length.

Closed loop, 500 episodes x 5 parts = 2500 attempts each, judged against the true compartment:

| Part poses from | Parts placed | Position error before the grasp, median / max | Placement error, median | Cycle time, median |
|---|---|---|---|---|
| Simulator (ground truth) | 100 % (99.8-100) | 0 | 0.9 mm | 8.60 s |
| **PartNet + wrist camera** | **100 % (99.8-100)** | 1.0 / 3.3 mm | 1.6 mm | 9.54 s |
| PartNet, head camera only | 99.4 % (99.0-99.6) | 4.2 / 12.7 mm | 2.9 mm | 8.70 s |
| Classical depth rules + wrist camera | 94.3 % (93.3-95.2) | 1.0 / 105.6 mm | 1.6 mm | 9.54 s |
| Classical depth rules, head camera only | 93.5 % (92.5-94.4) | 4.0 / 105.6 mm | 2.5 mm | 8.70 s |

Results: [PartNet + wrist](results/pick_place_camera_net.txt),
[PartNet head only](results/pick_place_camera_net_head_only.txt),
[classical + wrist](results/pick_place_camera_classical.txt),
[classical head only](results/pick_place_camera_classical_head_only.txt). Ranges are 95 % Wilson intervals.

The classical baseline (depth blob with hand-written rules on height, length and bore area) names the wrong part 4.4 %
of the time, mostly bolt and shaft. The wrist look cannot repair a wrong type, which is where the trained network
earns its place. The second look costs 0.84 s per part. Each camera look is given 0.1 s of processing time
(ASSUMED, not measured).

## Phase 5: defect inspection (Sim)

Each part type has one shape defect, made in the scripted CAD (`cad/build.py` writes them to `cad/step/defects/`),
and any part can carry corrosion patches:

| Part | Shape defect |
|---|---|
| Gear | one tooth broken off at the root |
| Bearing | top shield missing, balls visible |
| Shaft | 80 mm instead of 90 mm (wrong cut length) |
| Bolt | M10 x 40 mixed in with the M10 x 50 |
| Housing | one mounting hole not drilled |
| Any part | corrosion: 1-3 rust patches, 4-10 mm |

In the simulation each part body carries its normal mesh and, hidden, its defect mesh and rust patches; `sim/defects.py`
shows one per part (the short shaft and bolt also get shorter contact shapes).

**Where the robot looks:** the wrist-camera look of phase 4 now uses a pose that puts the camera, not the fingers,
above the part (`look_pose` in `sim/pick_place.py`). The camera sits 38 mm off the gripper axis; from the old hover
pose long parts were cut off at the image edge. From the new pose the whole part is in view at about 14 cm, and the
move from there to the grasp replaces the old one, so it costs no time.

**InspectNet** (`perception/inspect.py`, 1.9 M parameters) classifies a 384 x 384 px window of the wrist image
(about 110 mm, averaged to 192 x 192), colour plus height above the belt, into ok or one of the five defect labels.
It is trained on 16,000 synthetic wrist-camera crops, half of them defective, with random lights, colours, camera
calibration error and depth noise (`tools/make_inspect_data.py`, `tools/train_inspect.py`, 31 min on the M4's GPU).
A part counts as defective when p(defective) >= 0.071. That threshold was set on the validation set to keep false
rejects at or below 1 %; a missed defect costs more than a good part thrown away.

On 2000 held-out crops ([offline test](results/inspect_offline.txt)): every defective part caught (1001 of 1001),
2.1 % of good parts rejected (bolts 7.4 %, mostly called short), the defect named right 99.0 % of the time.

Closed loop, 500 episodes x 5 parts with 20 % defective parts (a test mix, ASSUMED, not a process figure); a good part
must end in its compartment, a defective part in the reject bin
([result](results/pick_place_camera_net_defects20.txt)):

| | |
|---|---|
| Sorted correctly | 2480 / 2500 = 99.2 % (98.8-99.5) |
| Defective parts caught and binned | 488 / 488 (99.2-100 %), each defect named right |
| Good parts rejected | 19 / 2012 = 0.9 % (0.6-1.5) |
| Other failures | 1 bolt dropped |
| Cycle time, good part / rejected part | 9.54 s / 8.44 s (median) |
| Part type from PartNet, defective parts included | 2500 / 2500 correct |

The phase 4 table above was measured with the earlier hover look; the phase 5 run uses the new look pose (final
position error median 0.9 mm, max 2.9 mm). Inspection sees the top of each part only: a defect on the underside would
pass.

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

Cameras and PartNet (phase 4):

```sh
uv run python tools/make_vision_data.py                      # -> data/vision/parts.npz, 12,000 images (about 4 min, 114 MB)
uv run python tools/train_vision.py                          # -> models/partnet.pt, results/vision_offline.*  (about 15 min)
uv run python tools/run_trials.py --episodes 500 --perception net        # PartNet + wrist camera (about 20 min)
uv run python tools/run_trials.py --episodes 500 --perception classical  # classical baseline + wrist camera
#   add --head-only to skip the wrist camera look
```

Defect inspection (phase 5):

```sh
uv run python tools/make_inspect_data.py     # -> data/inspect/inspect.npz, 16,000 crops (about 10 min)
uv run python tools/train_inspect.py         # -> models/inspectnet.pt, results/inspect_offline.*  (about 30 min)
uv run python tools/run_trials.py --episodes 500 --perception net --defects 0.2   # (about 22 min)
```

`models/partnet.pt` is included, so the trials run without retraining.

Change a dimension in `cad/params.py` and rerun the chain. The calc reads the robot data from the simulation scene
and the measured loads and trial results from `results/`. `results/calc_inputs.json` holds the robot data, so the
calc also runs without `sim/`.

## Layout

```
cad/params.py      every dimension and design value
cad/gripper.py     gripper parts (build123d)
cad/build.py       builds all parts (gripper and workstation), exports STEP and STL, writes the masses
sim/               MuJoCo scene, G1 setup, IK, cell controller, pick-and-place task, simulated RGB-D cameras,
                   defects (phase 5), fault injection (phase 7, in progress)
rl/                grasp environment and SAC training (phase 6, in progress)
perception/        PartNet, the classical baseline, the wrist-camera refinement, InspectNet
models/            trained PartNet and InspectNet weights
tools/             calc, FEA, interference check, BOM, drawings, trials, loads, reachability, demo video,
                   vision dataset and training
docs/              drawings (PDF), BOM, README images
results/           calc report, FEA, interference, trials, simulation loads, reachability, vision results
thirdparty/        Unitree G1 model from MuJoCo Menagerie (g1.xml and its meshes only)
```

## License

MIT, see [LICENSE](LICENSE). The Unitree G1 model in `thirdparty/unitree_g1` is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) under its own BSD-3-Clause
license (`thirdparty/unitree_g1/LICENSE`). Catalogue data of bought parts (HIWIN, maxon) belongs to their makers and is
cited, not redistributed.
