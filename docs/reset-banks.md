# Reset banks for the UTTER table (G1 + Sharpa, OmniReset style)

Code: `fad_sim/gen/` (`scene.py`, `ik.py`, `grasps.py`, `banks.py`), checks in `tests/test_reset_helix.py` and
`scripts/check_near_goal.py`, contact sheet with `scripts/render_reset_banks.py`. Background: OmniReset
(papers/omnireset-notes.md in the project files) and plan section 3.6.

## Pipeline

1. **Scene.** `python -m g1_utter.robot convex` writes `assets/scene_g1/scene_g1_convex.xml`: pelvis fixed, leg
   joints removed, hands collide (convex hulls), convex thread pieces, dt set to 1 ms by the generator.
   It needs the G1 + Sharpa meshes (`G1_SHARPA_DIR`) and mujoco 3.3.x: `robot.py` fails on the 3.12 CPU pin at
   `j.damping = kd` (damping is a 3-vector in `MjsJoint` there). The written XML loads on 3.12.
2. **Grasp bank** (`grasps.py`), per hand, on the leg only. A floating Sharpa hand (mocap base) is placed around the
   shaft (leg axis roughly along the thumb-pinky axis, random roll, position along the shaft away from the
   stub and collar, tilts, power or fingertip placement), fingers close with at most 0.15 rad of target lead per
   joint, the leg is released and settles into the grasp at zero gravity, then it must stay within 10 mm and
   10 deg of the hand under gravity along +-x, +-y, +-z of the hand and under a 0.15 N m torque about the leg
   axis both ways (0.25 s each). Thumb plus two other fingers (or palm) must touch.
   This replaces OmniPnP's Dexonomy pipeline for now (not run here).
3. **Banks** (`banks.py`). Each sampler proposes a scene (top upside down on the work table at a random pose that
   stays on the table, legs lying, seated or on the helix), places the hand(s) with damped least-squares IK
   (waist + arm, 4 mm / 0.05 rad tolerance), and the state is validated:
   - collision: no non-thread contact deeper than 1.5 mm, no thread-thread contact deeper than 0.5 mm, no robot
     contact with the floor;
   - settle: robot held at its pose (actuator targets with a static gravity offset), 100 steps, then 100 more over
     which resting parts move < 3 mm / 3 deg, a held leg < 5 mm / 5 deg relative to the hand, a leg in a socket
     < 1.5 mm in depth, a standing leg (regrasp) tilts < 3 deg, the support palm touches the top, and no actuated
     joint is more than 0.5 rad from its target.
   The state after the settle is stored.

| Bank | Content |
|---|---|
| `reaching` | top + 4 legs resting at random poses, waist, arms and fingers random around home |
| `near_object` | a leg resting on the table, hand 1.5-5 cm off a bank grasp (palm down, fingers not into the table), fingers 0-70 % closed |
| `grasped` | a leg held in the air, hand at a random 6D pose in the workspace |
| `near_goal` | leg held, in a socket: 60 % on the helix (tip depth U(0, 21.7 mm), yaw at the thread phase +- 5 deg); 40 % mouth perturbations from W1 (depth U(-3, 5 mm), lateral <= 3 mm, tilt <= 4 deg, any yaw) |
| `regrasp` | leg on the helix (depth U(3, 21.7 mm)) standing alone, hand open 1-4 cm off a grasp |
| `support_hand` | a right-hand `near_goal` state plus the left palm pressing on the top's rim |
| `assembly_progress` | 0-3 legs already seated in other sockets, the rest lying, and the next leg in one of `near_object`, `grasped`, `near_goal`, `regrasp` |

Manipulating hand: right in 75 % of states, left in 25 % (`support_hand`: right manipulates, left supports).
Socket choice: 70 % the socket nearest the working hand, 30 % any.

## Thread phase

`g1_utter/thread_convex.py` puts the male ridge at z = pitch * th / 2pi on the stub and the female ridge half a
pitch off in the socket. A leg with its tip at depth d is interleaved when its yaw about the socket axis is
`thread_yaw(d) = 2pi (d - stub_len) / pitch mod 2pi`. `tests/test_reset_helix.py` checks this on the UTTER-only
model: on-phase legs have no thread overlap at any depth in any socket, half a turn off overlaps by ~2 mm.

## File format (`<bank>.npz`)

| key | shape | meaning |
|---|---|---|
| `qpos`, `qvel` | (N, 96), (N, 91) | MuJoCo state of `scene_g1_convex.xml` (machine-specific XML, same joint order everywhere) |
| `ctrl` | (N, 61) | actuator targets that hold the state (fingers: squeeze targets of the grasp) |
| `pose_top`, `pose_leg0..3` | (N, 7) | world pose of each part's body frame, pos + quat (w, x, y, z) |
| `joint_q`, `joint_names` | (N, 61), (61,) | actuated joints by name (waist, arms, fingers) for other simulators |
| `meta` | (N,) JSON | leg, socket, side, grasp id, depth, yaw, mode, lateral, tilt, n_seated, kind, roles |
| `info` | JSON | counts, rejection reasons, seconds, seed |

Part frames: `top` origin at the centre of the table surface (+z surface normal, so -z world when upside down);
`leg{k}` origin at the foot, +z toward the threaded stub. The work table top is at z = 0.68 m, the pelvis is fixed at
(-0.12, 0, 0.79).

## v1 run (2026-12-20)

10,000 states per bank, 70,000 in total, CPU (4 cores, MuJoCo 3.12.0), generator at ff51f95, chunks merged with
`python -m fad_sim.gen.banks --merge`. Counts, rejection reasons and mixes: `bench/results/reset_banks_cpu_2026-12-20.json`.
Near-goal check (`scripts/check_near_goal.py`, 8 s, W1 hand drive): 100 / 100 helix states and 100 / 100 mouth
states seat (one sample of 200 states).

## Known gaps

- Upper body only: pelvis fixed, legs removed (as in `g1_utter/robot.py`). No whole-body pose bank or balance
  check (OmniPnP's pink_qp + BFM-Zero z0 inference); those need the Isaac stack.
- Only the hands collide. Arm and torso links are visual only in this scene, so an elbow can pass through the
  table in a stored state.
- Grasps come from a simple sampler, not Dexonomy; there are no prehensile grasps of the top (a rim pinch was
  tried and the opposed thumb collides with the wall), so the support hand presses on the rim.
- The robot model is rebuilt from public sources (unitree_ros G1 + sharpa-urdf-usd-xml Wave), with an estimated
  hand mount; the lab's `g1_29dof_sharpa_mj.urdf` may differ.
- Mixes are set by acceptance, not stratified. In `assembly_progress` the next-leg kind came out grasped 5,794,
  near_goal 3,623, regrasp 554, near_object 29 (near_object is accepted ~1 % of the time); near_goal is 71 % helix
  / 29 % mouth instead of 60 / 40. A per-kind quota in the generator fixes this.
- States are generated in MuJoCo; a Newton or Isaac env loads them through `pose_*` and `joint_q` and should
  re-run its own settle check.

## Two-hand banks (`two_hand_A`..`E`, 2026-12-21)

Screwing a leg in takes two hands: one keeps the upside-down top from turning or sliding, the other turns the leg.
`fad_sim/gen/two_hand.py` builds these states; the driver is the same (`--bank two_hand_B`).

1. Stance: the pelvis x/y/yaw is sampled per state (x in [-0.12, 0.04], y in +-0.10, yaw in +-0.35 rad). The
   pelvis is a fixed body, so its model pose is set per sample and stored in `meta["stance"]`; viewers and envs
   must apply it (`two_hand.apply_stance`). Without this, almost no state passes IK at table height.
2. Furniture: the top upside down with the working socket 0.30-0.48 m in front of the pelvis; leg 0 on the helix
   (tip depth U(0, seated - 3 mm), or within 3 mm of seated for phase E); the other legs lie on the table.
3. Holding hand (left): palm down on the rim edge (`rim_press`) or the plate's inside face (`plate_press`),
   8-25 cm from the socket. IK for this hand first, then the turning grasp with both targets (shared waist).
   The holding arm's targets put the palm 8 mm below the surface so it actually presses.
4. Turning hand (right): a grasp-bank grasp on the leg. Its stroke is measured by turning the hand target about the
   leg axis in 5 deg steps (advancing with the thread), IK on the turning arm only, collision-checked; grasps with
   a stroke under 45 deg are rejected.
5. Phase = position s in the stroke: A s < 0.15 (just grasped), B 0.3-0.7, C > 0.85 (end of the wrist range),
   D released (fingers open, hand 1.5-5 cm off the leg), E nearly seated.
6. Validation as for the other banks, plus: the holding palm must touch the top after the settle.

First run, 20 states per phase (`bench/results/two_hand_resets_cpu_2026-12-21.json`, commit in that file, one
seed per phase): 100 kept of 4,724 tries. Most rejections are IK (holding hand 2,051, turning hand 1,510) and
no reachable hold point (647). Stroke about the leg axis: median 87.5 deg over A-D (25-75 %: 75-105 deg).
All 100 states hold with `rim_press`; `plate_press` never passed (the palm cannot reach into the tray).

Push test (`scripts/push_test_two_hand.py`, top-table friction 0.1, 1 s push, pass = top moves < 3 cm):
4 N 37 / 100 with the holding hand vs 13 / 100 without; 8 N 13 / 100 vs 7 / 100. The pressing palm helps but is
weak, and the turning hand already anchors the top through the leg.

Gaps: right hand always turns (mirror for the other role); no pre-insertion state (leg held above the socket);
the holding hand only presses (no rim grip); arm links do not collide, so an elbow may pass through the table.

Phase F (leg held 3-30 mm above the mouth, lateral <= 5 mm, tilt <= 8 deg; commit 7d1e1cd, seed 16): 20 kept of
834 tries. Push test: 0 / 20 pass at 4 N and at 8 N, with or without the holding hand (median top travel 417 mm
with the palm vs 1,321 mm without, at 4 N). Without a leg in the thread only the palm holds the top, and a palm that
presses with a few newtons on a mu = 0.1 table cannot resist 4 N (it would need ~30 N of press). A holding hand that
grips the rim, or one chosen by a push test as on the Mac prototype, is the next step.
