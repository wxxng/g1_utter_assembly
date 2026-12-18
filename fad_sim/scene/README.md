# fad_sim/scene: G1 + Sharpa work-table scene (W2)

The MuJoCo reference is `g1_utter/robot.py`; this folder rebuilds the same scene on Newton 1.6.1 (MJWarp solver) and feeds the Isaac Lab 3 task in `fad_sim/tasks/touch`. Decisions and known differences: `docs/decisions/003-w2-scene.md`.

| File | What |
|---|---|
| `g1_sharpa.py` | gains / home pose / layout read from `g1_utter.robot`, robot MJCF and USD export, `reference_pd_table()` |
| `newton_scene.py` | Newton ModelBuilder scene (robot + table + UTTER or placeholder), stepping and the G6 throughput bench |
| `actuator_diff.py` | per-joint PD and collision-filter comparison against the reference, on any compiled MuJoCo model |
| `stub_robot.py` | a small URDF with the G1 + Sharpa naming scheme, for CPU tests |
| `test_scene_cpu.py` | CPU checks (CI) |

The G1 + Sharpa meshes are not in the repo. Point `G1_SHARPA_DIR` at the folder with `g1_29dof_sharpa_mj.urdf`.

```bash
# CPU checks on the stub robot (add --isaaclab when isaaclab is installed)
python -m fad_sim.scene.test_scene_cpu
# same checks on the real robot
python -m fad_sim.scene.test_scene_cpu --robot-dir $G1_SHARPA_DIR --isaaclab

# G6 throughput (GPU)
python -m fad_sim.scene.newton_scene --worlds 1024 --steps 2000 --dt 0.001 --device cuda:0 --json bench/results/G6_<date>.json

# Isaac Lab task: zero-action smoke, then PPO; FAD_SAVE_MJCF dumps the solver model for actuator_diff
FAD_SAVE_MJCF=/tmp/touch_mjwarp.xml python -m fad_sim.tasks.run zero --task Fad-G1Sharpa-Touch-Direct --num_envs 16 --max_steps 200 --viz none
python -m fad_sim.scene.actuator_diff --test /tmp/touch_mjwarp.xml --ctrl-from-joint-range
python -m fad_sim.tasks.run train --task Fad-G1Sharpa-Touch-Direct --num_envs 4096 --max_iterations 300
```

UTTER comes from W1: `newton_scene` calls `fad_sim.assets.utter.add_utter(builder, xform)` when that module exists (xform = top pose on the table, yawed +90 deg as in robot.build), otherwise it adds a placeholder box for the upside-down top.
