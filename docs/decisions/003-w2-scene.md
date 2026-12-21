# 003. G1 + Sharpa scene on Newton / Isaac Lab 3 (W2)

- Date: 2026-12-18
- Status: proposed (W2 PR)

## Context

The MuJoCo reference scene is `g1_utter/robot.py` (`build()`): pelvis fixed, leg joints removed, only hand links collide (convex hulls, at most 24 vertices), no robot self-collision, and position servos on waist (3), arms (14) and fingers (44) with the gains in `GAINS`. The touch task is `g1_utter/env_touch.py`. W2 rebuilds this on Isaac Lab 3.0.0 + Newton 1.6.1 (MJWarp solver) without changing `g1_utter/`.

## Findings (code-verified in the W2 container, 2026-12-18, Python 3.12, stub robot)

1. **`robot.build()` fails on mujoco >= 3.7.** `MjsJoint.damping` became an array, and `j.damping = kd` raises `TypeError`. Checked: 3.3.7, 3.5.0, 3.6.0 build; 3.7.0, 3.8.0, 3.10.0, 3.11.0, 3.12.0 raise. The CPU CI pin (mujoco 3.12.0, decision 002) therefore cannot build the G1 scene, and nothing in CI noticed because only the UTTER-only tests run. An upstream fix (`j.damping = [kd]`-style, after the user's OK) is needed before the MJWarp G1 baselines can be re-measured on the pinned stack.
2. **Isaac Lab's `MjcfFileCfg` needs the Isaac Sim MJCF importer.** `isaaclab[importers]==3.0.0` does not resolve from PyPI (`isaacsim-asset-isolated 6.2.0.0` wants `usd-exchange 2.3.0`, isaaclab wants 3.0.1). The kit-less route that works is our MJCF -> USD with `mujoco-usd-converter==0.6.0` (0.10 needs a newer mujoco, 0.11 installs `mujoco-core` 4.x over `mujoco`), then `UsdFileCfg`.
3. **Newton's USD import enables self-collision.** The converted USD keeps contype / conaffinity, but the articulation still got 466 hand-hand pairs. `NewtonArticulationCfg(self_collision_enabled=False)` on the spawn removes them; `ModelBuilder.add_mjcf(enable_self_collisions=False)` matches the reference directly.
4. **Newton puts kd on the servo, robot.build on the joint.** Newton writes `biasprm = [0, -kp, -kd]` (or a separate velocity servo, Isaac Lab path: 2 actuators per joint) and zero joint damping; robot.build writes `biasprm = [0, -kp, 0]` and joint damping kd. The force is the same (-kd * qdot, both implicit under implicitfast), so `actuator_diff` compares the effective kd.
5. **Newton writes no ctrl range.** robot.build clamps ctrl to the joint range; Newton leaves ctrl unlimited and writes a force range from the effort limit. The task clamps targets to the joint range (as env_touch.py already did), and the effort limit is set to 1e6 (unlimited, as in robot.build).
6. **`GroundPlaneCfg` downloads its USD from S3.** Replaced by a static slab so the task needs no network.

## Decision

- `fad_sim/scene/g1_sharpa.py` reads gains, home pose, collision rule and layout from `g1_utter.robot` (import, never copy), so upstream retuning flows through.
- Robot import: robot-only MJCF from `robot._robot_spec()` with joint damping and armature zeroed (the actuator config supplies them). Newton path: `ModelBuilder.add_mjcf`. Isaac Lab path: MJCF -> USD (`mujoco-usd-converter`) -> `UsdFileCfg`; `MjcfFileCfg` stays selectable (`FAD_ROBOT_IMPORTER=mjcf`) for machines with Isaac Sim.
- Equality check: `fad_sim/scene/actuator_diff.py` compares, per actuated joint, servo type, kp, effective kd, armature, range and force limit, plus the collision filter, against `reference_pd_table()` (what robot.build assigns). It reads any compiled MuJoCo model, including `MJWarpSolverCfg.save_to_mjcf` dumps from the GPU run.
- UTTER: W1's `build_utter_convex` at robot.build's poses when `fad_sim/thread/convex.py` exists (W1 branch `claude/project-thread-z7rliu`, commit a590dc1), otherwise a placeholder top box. G6 numbers on the placeholder are marked not comparable.
- Collision masks: SolverMuJoCo keeps authored contype / conaffinity only when every colliding shape carries them in one `mujoco:collision_mask_domain` (W1 finding). The scene tags robot 2/1 and world 1/3 (robot.build's values) and re-applies W1's domain after `replicate()`, because `replicate()` gives each source builder a new domain id (code-verified: without the re-tag the solver regenerated masks).

## Results (code-verified, stub robot: 37 actuated joints; W2 container, CPU, 2026-12-18)

| Check | Result |
|---|---|
| reference_pd_table vs robot.build compiled scene (mujoco 3.6.0) | 37/37 joints equal |
| Newton `add_mjcf` + SolverMuJoCo (MuJoCo CPU, 1 world) | 37/37 equal (kp, kd, armature, range); hands only collide; no self-collision |
| Isaac Lab task, kit-less, CPU, 2 envs, 50 steps | runs, obs 154 = 3 x 37 + 43, no termination; save_to_mjcf dump 37/37 equal, collision filter equal |
| rsl_rl PPO through `fad_sim.tasks.run train`, 8 envs, 3 iterations, CPU | runs |
| Newton scene + W1 convex UTTER (a590dc1 files overlaid, not committed here), MuJoCo CPU, 0.5 s | masks kept (hands 2/1, world 1/3, UTTER 1/1, threads 8/8, bore 9/9); threads touch neither hands nor floor; top and leg poses equal robot.build's (mujoco 3.6) to 0.1 mm; finite |

The real robot (61 actuated joints) has not been checked: it needs `G1_SHARPA_DIR` on a GPU node.

## Open

- OmniPnP's Sharpa settings: no public source found for "OmniPnP" (2026-12-18). Need the repo or paper link to compare; the gains here are the Sharpa Wave Isaac tuning already in `robot.py` (index MCP_FE: kp 4.76, kd 0.183, armature 0.00265).
- Hand points are body origins in the Isaac Lab task (env_touch used collision-geom centres); a few mm difference in the reward.
- `mujoco-usd-converter` 0.6.0 is old; revisit with the next pin bump.

## GPU check with the real robot (2026-12-21)

RTX 4090, 1024 worlds, one run each; numbers and run ids in `bench/results/w2_scene_gpu_2026-12-21.json`.

- All 61 joints match the reference gains and ranges. Idle, 2 s: no divergence, no dropped contacts.
- **Loose legs can diverge.** With random joint targets (+-30 % of the range) 5 and 11 of 1024 worlds went NaN within 5 s in two runs.
  In every one the first thing to blow up was a leg knocked loose by a hand. MJWarp does not integrate the gyroscopic term
  implicitly for free bodies (MuJoCo CPU stays stable), so a thin leg spinning above about 150 rad/s speeds up on its own, even
  in the air. Halving dt or adding damping 1e-4 only makes it rarer. RL tasks should end the episode when a part spins
  faster than about 50 rad/s, and still reset worlds with a non-finite state.
- MJWarp sizes its convex scratch by nconmax. `NCCDMAX` bounds it; raise it (2048 fits in 22 GB) when all four legs are seated.
- Not checked yet: the Isaac Lab task on GPU with the real robot, and the PPO smoke run.
