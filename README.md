# HumanoidIQ: a gripper I designed for the Unitree G1, tested in simulation

I designed a two-finger parallel gripper for the right wrist of the Unitree G1 humanoid, and tested it on the G1 in
the MuJoCo simulation: the robot picks machine parts off a conveyor and sorts them into a storage rack. I sized the
gripper for the G1: it mounts on the G1's wrist flange (hole pattern ASSUMED), its weight (660 g with the wrist
camera) keeps the peak load on the G1's wrist joints at 1.13 N*m against limits of 5 N*m or more (Sim), and every
grasp and move is planned within the G1's arm reach and joint limits. The design is fully scripted: one parameter
file drives the CAD, the calculations, the FEA, the interference check, the bill of materials, the 2D drawings and the
simulation scene.

Milestone 1 covers the mechanical design and conventional pick-and-place with known part poses. Phase 4 adds
cameras: a small trained network finds and identifies each part in the head-camera image, and a second look with the
wrist camera corrects the position before the grasp. Phase 5 adds defect inspection: the same wrist-camera look
checks each part, and defective parts go to the reject bin. Phase 6 trains a closed-loop grasp policy with
reinforcement learning (SAC) on the wrist camera's depth image. Phase 7 injects faults and adds recovery: retries
after a missed or dropped grasp (detected by pad force sensors), and a check of every placement, with a re-pick when
a part is in the wrong compartment.

> Every number below is either **Calc** (hand calculation from the CAD and catalogue data) or **Sim** (simulation:
> FEA or MuJoCo). The tests ran on a simulated G1; the gripper has not been built or tested on a real G1 yet.

![A gear slips out of the grip, lands on its edge, is pushed flat, picked again and placed](docs/images/pick_place.gif)

*A forced slip and its recovery (Sim, 3x speed): the pad force sensors notice the lost gear, the belt brings it back,
the robot pushes the gear flat from its edge, grasps it again and places it in its compartment.*

Full demo video (6:21, the gripper design and all seven steps, from pick-and-place to fault recovery):
[Milestone 2 release](https://github.com/Das2905/HumanoidIQ-Industrial-Autonomous-Robotics/releases/tag/milestone-2).

## How I validated the design in robotics simulation

I validated the gripper on a simulated Unitree G1 in MuJoCo, from the single part up to the full cell with faults.
Each test runs the same task code; trials are 500 episodes x 5 parts = 2500 attempts.

| What I tested | How | Result (Sim) |
|---|---|---|
| Strength of the jaw | FEA of the jaw at the 40 N clamp force | peak 11.9 MPa, 36 times below yield |
| Fit of all parts | CAD interference check of all 21 parts, fingers at 6 and 60 mm opening | no clashes |
| Reach on the G1 | 400,000 random waist and arm postures of the G1 with the gripper | [reach map](results/reachability.txt), used to place the conveyor, rack and reject bin within reach |
| Loads on the G1's wrist | joint torques during the pick-and-place trial | peak 1.13 / 0.81 / 1.10 N*m (roll / pitch / yaw), limits 25 / 5 / 5 N*m |
| Clamp force | pad contact forces during the trial | peak 40.3 N per pad, set to 40 N |
| Pick and place | part poses from the simulator | 2500 / 2500 placed, median error 0.9 mm |
| With cameras | head-camera network + wrist-camera (D405) second look | 2500 / 2500 placed |
| Defect inspection | 20 % damaged parts, wrist-camera network | 488 / 488 damaged parts caught, 6 / 2012 good parts rejected |
| Learned grasp | SAC policy on the wrist camera's depth image | 2492 / 2500 placed |
| Faults and recovery | injected slips, knocks and nudges, up to 2 retries | 2496 / 2500 placed (2260 without recovery) |
| Robustness to the physics model | friction, part mass and contact stiffness randomized per episode | slips recovered 487 / 500, misplaced parts put right 492 / 500 |

The details and the result files are in the sections below. These are simulation results: they show the design and
the software work together on the G1 model, not that the real gripper does. Contact physics in particular (friction,
slips, bounces) is a model, which is why the last row tests how much the results depend on it.

## Simulation results (Sim)

500 episodes, each with the five parts (gear, bearing, shaft, bolt, housing) once in random order, so 2500 attempts.
Part poses come from the simulator (ground truth). Success means the part rests inside its own rack compartment.
([full result](results/pick_place_ground_truth.txt))

| | |
|---|---|
| Parts placed | 2500 / 2500 (95 % Wilson interval 99.8 to 100 %) |
| Placement error, part centre to compartment centre | median 0.9 mm, 95th percentile 2.9 mm, max 5.6 mm |
| Robot cycle time per part (belt stopped to back at ready) | median 8.60 s |
| Peak torque on the G1 wrist joints (roll / pitch / yaw) | 1.13 / 0.81 / 1.10 N*m, limits 25 / 5 / 5 N*m ([loads](results/sim_loads.json)) |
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
| Wrist | Intel RealSense D405 on a bracket on the gripper (see [the gripper](#the-gripper)) | 640 x 480, 58 deg vertical | 20 mm at 1 m (about 1 mm at 0.2 m) | 0.5 mm, 0.25 deg |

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
| **PartNet + wrist camera** | **100 % (99.8-100)** | 0.9 / 3.0 mm | 1.3 mm | 9.54 s |
| PartNet, head camera only | 99.6 % (99.2-99.8) | 4.2 / 12.8 mm | 2.9 mm | 8.70 s |
| Classical depth rules + wrist camera | 94.3 % (93.3-95.2) | 0.9 / 65.0 mm | 1.4 mm | 9.54 s |
| Classical depth rules, head camera only | 93.6 % (92.6-94.5) | 4.0 / 92.0 mm | 2.5 mm | 8.70 s |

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
above the part (`look_pose` in `sim/pick_place.py`). The camera sits 52 mm above the gripper axis; from the old hover
pose long parts were cut off at the image edge. From the new pose the whole part is in view at about 15 cm, and the
move from there to the grasp replaces the old one, so it costs no time.

**InspectNet** (`perception/inspect.py`, 1.9 M parameters) classifies a 384 x 384 px window of the wrist image
(about 110 mm, averaged to 192 x 192), colour plus height above the belt, into ok or one of the five defect labels.
It is trained on 16,000 synthetic wrist-camera crops, half of them defective, with random lights, colours, camera
calibration error and depth noise (`tools/make_inspect_data.py`, `tools/train_inspect.py`, 28 min on the M4's GPU).
A part counts as defective when p(defective) >= 0.088. That threshold was set on the validation set to keep false
rejects at or below 1 %; a missed defect costs more than a good part thrown away.

On 2000 held-out crops ([offline test](results/inspect_offline.txt)): 99.9 % of defective parts caught (1 corroded
part missed), 1.0 % of good parts rejected (shafts 2.9 %), the defect named right 99.5 % of the time.

Closed loop, 500 episodes x 5 parts with 20 % defective parts (a test mix, ASSUMED, not a process figure); a good part
must end in its compartment, a defective part in the reject bin
([result](results/pick_place_camera_net_defects20.txt)):

| | |
|---|---|
| Sorted correctly | 2494 / 2500 = 99.8 % (99.5-99.9) |
| Defective parts caught and binned | 488 / 488 (99.2-100 %), each defect named right |
| Good parts rejected | 6 / 2012 = 0.3 % (0.1-0.6): 4 bolts, 2 shafts |
| Other failures | none |
| Cycle time, good part / rejected part | 9.54 s / 8.44 s (median) |
| Part type from PartNet, defective parts included | 2500 / 2500 correct |

All rows of the phase 4 table were measured with the new look pose and the D405 in its bracket. Inspection sees the
top of each part only: a defect on the underside would pass.

## Phase 6: a learned grasp (SAC) (Sim)

The scripted grasp goes straight down over the estimated centre; it needs the extra wrist-camera look of phase 4
to be reliable. Phase 6 instead trains a policy that grasps in closed loop: every 0.1 s it sees the wrist camera's
depth image (as a 24 x 32 height map) and its own state (height, finger opening, pad contacts, how far it has
turned) and moves the gripper by up to 8 mm and 0.15 rad. When it goes all the way down, the fingers close.

**Training environment** (`rl/grasp_env.py`): the same CAD gripper, masses, pads and force-limited finger drive as on
the G1, on a floating base with x, y, z and yaw position servos, above the conveyor belt. Each episode starts at hover
height above where the head camera thinks the part is (error 6 mm, 1 sigma, in training) and randomizes the part, its
pose (up to 60 mm from the belt centre, near the side guides), pad friction 0.5-1.0, belt friction 0.4-0.8, part mass
x0.8-1.25, light and depth noise. Reward: +10 if the part is still held after a 6 cm lift, -0.02 per step, and
potential-based shaping (distance to the grasp point, heading error, height), which leaves the best policy unchanged.

**How it was trained** (`rl/train_sac.py`, [curve](results/rl_training.json)), and what did not work first:
- Plain SAC never learned to close: a random close almost always happens far above the part, so closing looked bad.
  With an explicit close action it stayed at 0 % after 60,000 steps. The fix was to drop the close action: the fingers
  close when the policy goes down to grasp height (which is the same for all five parts).
- 40,000 steps of demonstrations from a scripted expert that knows the true pose go into the replay buffer, and the
  actor is first fitted to them (behaviour cloning). The policy itself never sees the true pose, only the camera.
- With SAC's default settings the first updates destroyed the cloned policy (95.5 % before SAC, 0 % after 20,000
  steps). A critic-only warm-up of 20,000 updates, a fixed small entropy bonus (0.01) and a lower learning rate
  (1e-4) fixed that.
- First run (wrist camera as a virtual point): 95.5 % before SAC, 68 % at 20,000 steps, 98.5 % at 40,000, 100 % at
  100,000 (200 test episodes each).
- Moving the wrist camera to the real D405 bracket position shifted the camera 14 mm relative to the fingers, and
  the old policy dropped to 9.6 % (and InspectNet rejected 30 % of good parts), so both were retrained. The retrained
  policy (`--steps 200000`): 98.5 % from behaviour cloning, then down to 0 % from 20,000 to 60,000 steps despite the
  warm-up, back to 62.5 % at 100,000, 92.5 % at 120,000 and 99.0 % at 180,000 (kept: the best test), 98.0 % at
  200,000. About 35 min on the laptop's CPU. The collapse and recovery shows the training is still fragile.

Training curves of all three learned parts, on validation data they were not trained on
([script](tools/plot_training.py)):

![Training curves of PartNet, InspectNet and the SAC grasp policy](docs/images/training_curves.png)

**Result in the training environment** ([evaluation](results/rl_grasp_eval.txt)), 1000 episodes per policy, the
same episodes for each:

| Start error (1 sigma) | SAC policy, closed loop | Scripted, from the head estimate | Scripted, from the true pose |
|---|---|---|---|
| 4 mm (the head camera's) | **98.6 %** (97.7-99.2) | 94.3 % (92.7-95.6) | 99.1 % (98.3-99.5) |
| 8 mm (a badly calibrated head camera) | **98.3 %** (97.3-98.9) | 77.2 % (74.5-79.7) | 99.2 % (98.4-99.6) |

All three take about 9 steps (0.9 s) from hover to grasp. The policy comes within 1 point of knowing the true pose
(its weak part is the bolt, 94-96 %), and is much better than the scripted grasp from the same estimate when the
estimate gets worse (bearings, gears and housings suffer most: a finger lands on or in the part).

**On the G1** (`rl/policy.py`): the same policy drives the G1's gripper, its actions turned into 0.1 s straight-line
TCP moves through the arm's collision-checked IK, from the head camera's estimate alone (no extra wrist-camera look):
| Grasp on the G1 (PartNet poses, 500 episodes x 5 parts) | Success | Placement error, median / 95th pct | Cycle time, median |
|---|---|---|---|
| Scripted, head camera only | 2489 / 2500 = 99.6 % (99.2-99.8) | 2.9 / 7.9 mm | 8.70 s |
| Scripted, head camera + wrist-camera look (phase 4) | 2500 / 2500 = 100 % (99.8-100) | 1.3 / 4.4 mm | 9.54 s |
| **SAC policy, head camera only** | **2492 / 2500 = 99.7 % (99.4-99.8)** | 4.2 / 10.2 mm | **8.80 s** |

([result](results/pick_place_camera_net_head_only_sac.txt)) The policy is on a par with the scripted head-only grasp
(99.7 % vs 99.6 %, the intervals overlap) and 0.74 s faster per part than the extra wrist-camera look. Its 8 failures:
3 times it did not reach grasp height in time, 2 grasp misses, 1 drop, and 2 housings for which the arm's IK found no
path to the rack. The cost: the policy does not grasp the part exactly at its centre, and the placement step does not
know the offset, so placement errors are larger (median 4.2 mm, 95th percentile 10.2 mm, still inside the
compartments). Before the camera moved, the first policy placed 2499 / 2500.
The policy was trained only in the floating-gripper environment, and from one
training run.

## Phase 7: faults and recovery (Sim)

`sim/faults.py` injects three faults, each drawn independently per attempt (rates are a test mix, ASSUMED, not
measured on any line):

| Fault | Rate | What happens |
|---|---|---|
| Nudge | 15 % | the part is kicked (0.20-0.35 m/s) just before the fingers close |
| Slip | 10 % | pad friction drops to 0.003 during the lift (an oily part): the part falls out |
| Knock | 10 % | the part is kicked (0.4-0.8 m/s) as the fingers open over the rack |

Recovery (`sim/pick_place.py`): after closing, and again after the lift, the robot reads a force sensor in each
gripper pad (simulated from the pad contact forces, `Cell.pad_forces`). Both pads must press with at least 10 N (the
drive clamps with 40 N per jaw), and the fingers must not have closed on nothing. Otherwise it is a miss or a drop.
The simulator's own record of where the part is serves only to score the check: in a 40-episode check (faults and
retries on) the pad sensors agreed with it on all 228 lifts (199 held, 29 dropped). After a miss or a drop the robot
goes back to the ready pose and tries again, up to 2 times:

- **Find the part again.** A slipping part is squeezed out of the fingers and can land 20 cm away, on its edge or
  against a side guide, and a shaft keeps rolling. The head camera searches the whole belt (depth above a belt plane
  fitted in the same image, `search` in `perception/estimator.py`) and waits until two frames 0.25 s apart agree,
  so the part has stopped moving. A part up the belt is brought back to the light barrier by the belt, a part at the
  end stop is moved away from it by running the belt back. Off the belt, the part is reported lost.
- **Never grasp blind.** If the wrist-camera look does not see the part, the attempt stops there.
- **Mind the guides.** A finger angle is used only if the open fingers, and the space they sweep while closing, stay
  clear of the side guides and the end stop (layout from the CAD). Next to a guide the fingers open only to the part
  width + 12 mm, and the hand may turn the other way round.
- **Fix the part's pose first.** A gear or bearing standing on its edge (the wrist camera measures its height) is
  pushed over with the closed fingers. A shaft lying along a guide, too close for a finger, is rolled away from it
  with the edge of one finger.

**Check every placement, and put a misplaced part right.** After every placement the wrist camera looks into the
compartment. If it sees no part there, the robot looks again from 14 cm higher, straight above the compartment: from
hover height the 45 mm walls hide a band about 26 mm wide along each wall, from up here about 10 mm. If the part is
still not there, the robot finds it in another compartment. From above a corner compartment the far column is out
of view, so the robot then looks above each other column in turn. It re-picks the part with the same steps as on
the belt (wrist look, fingers clear of the walls, pad-force check) and puts it into its own compartment, then checks
again; a second try follows if the re-pick fails. A part pushed into a corner, too close to the walls for the fingers
to get round it, is first slid out: with the fingers wide open, one finger goes down into the gap between the part
and a wall and pushes the part towards the compartment centre. What the robot cannot put right it flags for the
operator.

500 episodes x 5 parts, PartNet + wrist-camera look, the same seeds in both runs
([without recovery](results/pick_place_camera_net_faults.txt),
[with recovery](results/pick_place_camera_net_faults_recovery2.txt)):

| | Without recovery | With recovery (2 retries) |
|---|---|---|
| Parts placed | 2260 / 2500 = 90.4 % (89.2-91.5) | **2496 / 2500 = 99.8 % (99.6-99.9)** |
| Failures | 240 dropped | 1 gear dropped three times (three slips in a row), 2 gears fell off the belt, 1 shaft grasped but not placeable |
| Parts that needed a retry | - | 244, of which 240 ended in their compartment (5 were first pushed over) |
| Cycle time, median | 9.54 s | 9.88 s, max 32.7 s |
| Placement check | - | 0 flagged, 0 misplaced parts missed |
| Failures the robot did not notice | - | **0 of 4** |

Slips are only 10 % of attempts, so the full trial meets few of the hard cases. The recovery bench
(`tools/bench_recovery.py`, [result](results/recovery_bench.txt)) forces a slip on the first lift of every part,
100 episodes per part; "before" is the same bench on the code of the first phase 7 version:

| Part (100 forced slips each) | Before ([result](results/recovery_bench_before.txt)) | After | After: what happened |
|---|---|---|---|
| Gear | 45 | **98** | 6 pushed over from their edge first; 1 fell off the belt, 1 left standing on its edge |
| Bearing | 91 | **99** | 1 fell off the belt |
| Shaft | 50 | **96** | 4 rolled off a guide first; 2 fell off the belt, 1 against a guide, 1 grasped but not placeable |
| Bolt | 100 | **100** | - |
| Housing | 96 | **100** | - |
| All | 382 / 500 = 76.4 % (72.5-79.9) | **493 / 500 = 98.6 % (97.1-99.3)** | |

A recovered part takes 17.5 s (median, max 33.1 s) instead of 9.5 s.

Knocks in the full trial never moved a part out of its compartment, so the re-pick is tested on its own: the same
bench with `--fault misplace` moves the part, after the release, to a random spot in another, empty compartment
(a test fault that uses the simulator's knowledge of the rack), and `--fault knock` knocks every part at the release
([misplace](results/recovery_bench_misplace.txt), [knock](results/recovery_bench_knock.txt)):

| Part (100 each) | Misplaced: back in its compartment | Slid out of a corner first | Flagged for the operator | Knocked: placed |
|---|---|---|---|---|
| Gear | 100 | 2 | 0 | 100 |
| Bearing | 100 | 4 | 0 | 100 |
| Shaft | 100 | 0 | 0 | 100 |
| Bolt | 100 | 0 | 0 | 100 |
| Housing | 93 | 25 | 7 | 100 |
| All | **493 / 500 = 98.6 % (97.1-99.3)** | 31 | 7 | **500 / 500** |

None of the 1000 placements was reported correct while the part was in the wrong compartment. A re-picked part takes
20.7 s (median, max 36.3 s). The 7 flagged housings were pushed into a corner at an angle where neither a grasp
across their 45 mm width nor a push fits.

**How much do the results depend on the contact physics?** Pushes, rolls, slides and the slip itself are MuJoCo
contact models. With `--physics` every episode gets its own physics, scaled from the nominal model by random factors
(`Cell.PHYSICS_RANGES`): pad friction x0.75-1.25 (0.6-1.0), part, belt and fixture friction x0.67-1.33 (0.4-0.8),
part mass +-15 %, contact time constant x0.5-2 (stiffer to softer contacts)
([slip](results/recovery_bench_physics.txt), [misplace](results/recovery_bench_misplace_physics.txt)):

| 100 episodes per part | Nominal physics | Randomized physics |
|---|---|---|
| Slip recovered | 493 / 500 = 98.6 % (97.1-99.3) | **487 / 500 = 97.4 % (95.6-98.5)** |
| Misplaced part back in its compartment | 493 / 500 = 98.6 % (97.1-99.3) | **492 / 500 = 98.4 % (96.9-99.2)** |
| Failures the robot did not notice | 0 | 0 |

- Most of the extra slip failures are parts lost off the belt: with stiffer contacts a dropped part bounces further
  (success 95.8 % in the stiffer half of the range, 98.4 % in the softer half). Lower fixture friction costs
  2 points the same way. Once the part is still on the belt, recovery works across the range.
- Shafts were rolled off a guide 12 times under randomized physics, and recovered as at nominal physics.
- A gear standing on its edge is a fragile balance in the model: with randomized contacts only 1 gear stayed on its
  edge (6 in 100 at nominal physics). So the push-over is shown only at nominal physics.
- The bench found one real weakness, now fixed: with soft contacts the pads sink up to 2.6 mm into each side of the
  10 mm bolt, and the first finger-opening check called a firm 37 N grip a miss. The pad force now decides, and the
  opening only catches fingers that closed on nothing.

This shows how sensitive the recovery is to the contact model within plausible ranges. It is not a substitute for
tests on hardware: real friction, compliance and a real slip are not uniform random scalings of a simulation.

What this shows and what it does not:
- Slips caused every failure without recovery. Nudges and knocks caused none: the closing fingers re-centre a nudged
  part, and the compartment walls hold a knocked one.
- The first phase 7 version reached 97.6 % (2439 / 2500): it looked for a dropped part only in the stop zone,
  grasped where the part had been, and closed fingers into the side guides. Those were found by replaying the
  failures one by one; the fixes do not change any first attempt (30 parts compared, identical).
- A part that falls off the belt, or slips three times in a row, is not recovered; both are reported.
- The faults, the pushes, the rolls and the slides are simulated: friction, rolling and squeezing out of a slippery
  grip are MuJoCo contact models, not measurements. The randomized-physics bench above bounds how much that matters
  inside the model, not on hardware.
- The pad force sensor is simulated from contact forces: no noise, drift or calibration error is modelled.
- The misplace fault moves the part with the simulator; how often a real part ends up in the wrong compartment is
  not known.

## The gripper

I designed the gripper for the Unitree G1's right wrist and tested it on the simulated G1 (all results above). The
G1's wrist interface is ASSUMED, because Unitree publishes no drawing of it
(see [bought parts](#bought-parts-and-assumptions)).

![Gripper assembly drawing](docs/images/gripper_assembly.png)

| | |
|---|---|
| Stroke | 6 to 60 mm opening between the pads |
| Clamp force | 40 N per jaw, set by the motor current limit |
| Jaw speed | 60 mm/s per jaw |
| Drive | maxon DCX 16 L + GPX 16 3.9:1 gearmotor, 1:1 POM spur gears, Tr8x1.5 lead screw with right- and left-hand threads, bronze nuts |
| Holding | Self-locking lead screw: the grip holds with the motor switched off |
| Guide | HIWIN MGN9 rail with two MGN9C carriages |
| Size | 134 x 56 mm (101 mm high with the camera), wrist face to fingertips 115 mm |
| Wrist camera | Intel RealSense D405 (42 x 42 x 23 mm, 58 g) on an aluminium L-bracket on the cover, front glass flush with the jaw face |
| Mass | 660 g (CAD), 696 g including fasteners (BOM) |

One lead screw with opposite threads on each half moves both jaws symmetrically. Each jaw sits on its own carriage. A
bronze nut slider pushes the jaw through a slot in the housing wall, and the carriages take the jaw moments.

The wrist camera sits on top of the gripper, its lens 52 mm above the gripper axis, and looks along the gripper axis past the fingertips (they stay
out of its view). Before a grasp the robot moves the camera straight above the part: it is then 114 mm or more from
the top of the part, inside the D405's 70-500 mm working range (Calc, section 11 of the report). The simulated
camera sits at the D405's depth origin, 3.7 mm behind the front glass. Until this version the wrist camera was only a
point in the simulation, with no part, bracket or mass; adding them made the gripper 80 g heavier.

## Design results

**Calculations: all 30 checks pass** ([full report](results/calc_report.md))

| Check | Value | Limit | Margin |
|---|---|---|---|
| Grip force needed, worst part (gear at its Sim peak acceleration), oily pads (mu 0.1), safety factor 2 | 25.0 N | 40 N | 1.6 |
| Gear root stress, every grip (Lewis) | 10.8 MPa | 20 MPa | 1.8 |
| Gear root stress, stall if the current limit fails | 30.8 MPa | 60 MPa | 1.9 |
| Gearmotor stall torque at 15 V | 219 N*mm | >= 171 N*mm | 1.3 |
| Gearmotor stall vs. gearhead intermittent torque | 243 N*mm | 250 N*mm | 1.03 |
| Guide pitch moment M_P (MGN9C) | 2.61 N*m | 7.35 N*m | 2.8 |
| Jaw screws: thread stripping in the carriage | 1.58 kN | 4.07 kN | 2.6 |
| Load on the G1 wrist pitch joint, static | 1.43 N*m | 5 N*m | 3.5 |
| Wrist camera range at the look poses (D405: 70-500 mm) | 114-289 mm | 70 / 500 mm | 1.6 |

**FEA of the jaw** (Sim, [script](tools/fea_finger.py)). The model has 57,787 quadratic tetrahedra, with 40 N applied
on the pad. Peak von Mises stress is 11.9 MPa in the R1 root fillet, a margin of 36 to yield. Pad deflection is
13.9 um against 11.8 um from beam theory; the difference is because the base plate also bends. The FEA changed the
design twice: the root fillet was added, and the carriages moved 5 mm outboard so the jaw screws could be fitted.

![FEA of the jaw](results/fea_finger.png)

**Interference check** ([result](results/interference.txt)). All 21 parts are checked in pairs at both ends of the
stroke. No clashes; the only overlap is the intended press fit of the gear on the lead screw.

**Drawings** ([all sheets](docs/drawings/gripper_drawings.pdf)). The set has an assembly drawing with BOM and 10 part
drawings in first-angle projection, toleranced to ISO 2768-mK, with hole tables, materials and masses.
**BOM**: [docs/bom.md](docs/bom.md), 29 items.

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
| Wrist camera D405 | Confirmed: 42 x 42 x 23 mm, 58 g, depth origin 3.7 mm behind the glass, ideal range 70-500 mm, depth field 87 x 58 deg. ASSUMED: spacing (25 mm) and depth of the two M3 threads on the back: check on the Intel drawing before making the bracket | [D405 product page](https://www.realsenseai.com/products/stereo-depth-camera-d405/), [D400 series datasheet](https://www.mouser.lt/datasheet/3/1020/1/Intel-RealSense-D400-Series-Datasheet-July-2023.pdf) |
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
uv run python tools/make_demo_full.py             # -> out/demo_full.mp4 (phases 1-7, about 6.5 min of video)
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

Learned grasp (phase 6) and recovery (phase 7):

```sh
uv run python rl/train_sac.py --steps 200000   # -> models/grasp_sac.zip, results/rl_training.json (about 45 min)
uv run python tools/eval_grasp.py              # -> results/rl_grasp_eval.*  (SAC vs scripted, about 5 min)
uv run python tools/run_trials.py --episodes 500 --perception net --head-only --grasp sac   # SAC on the G1
uv run python tools/run_trials.py --episodes 500 --perception net --faults                # faults, no recovery
uv run python tools/run_trials.py --episodes 500 --perception net --faults --retries 2    # faults + recovery
uv run python tools/bench_recovery.py --episodes 100   # -> results/recovery_bench.*  (a slip forced on every part)
uv run python tools/bench_recovery.py --episodes 100 --fault misplace   # re-pick from the wrong compartment
uv run python tools/bench_recovery.py --episodes 100 --fault knock      # knocked at release (false alarms?)
uv run python tools/bench_recovery.py --episodes 100 --physics          # randomized friction, mass, contacts
uv run python tools/plot_training.py                   # -> docs/images/training_curves.png
```

The trained models in `models/` are included, so the trials run without retraining.

Change a dimension in `cad/params.py` and rerun the chain. The calc reads the robot data from the simulation scene
and the measured loads and trial results from `results/`. `results/calc_inputs.json` holds the robot data, so the
calc also runs without `sim/`.

## Layout

```
cad/params.py      every dimension and design value
cad/gripper.py     gripper parts (build123d)
cad/build.py       builds all parts (gripper and workstation), exports STEP and STL, writes the masses
sim/               MuJoCo scene, G1 setup, IK, cell controller, pick-and-place task, simulated RGB-D cameras,
                   defects (phase 5), fault injection (phase 7)
rl/                grasp environment, SAC training, the policy on the G1 (phase 6)
perception/        PartNet, the classical baseline, the wrist-camera refinement, InspectNet
models/            trained PartNet, InspectNet and SAC grasp policy weights
tools/             calc, FEA, interference check, BOM, drawings, trials, loads, reachability, demo video,
                   vision dataset and training, recovery benches (slip, misplace, knock, randomized physics),
                   training curves
docs/              drawings (PDF), BOM, README images
results/           calc report, FEA, interference, trials, simulation loads, reachability, vision results
thirdparty/        Unitree G1 model from MuJoCo Menagerie (g1.xml and its meshes only)
```

## License

MIT, see [LICENSE](LICENSE). The Unitree G1 model in `thirdparty/unitree_g1` is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) under its own BSD-3-Clause
license (`thirdparty/unitree_g1/LICENSE`). Catalogue data of bought parts (HIWIN, maxon) belongs to their makers and is
cited, not redistributed.
