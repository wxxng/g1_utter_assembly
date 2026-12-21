# What this fork adds (status, 2026-12-21)

The goal is dexterous humanoid furniture assembly: a Unitree G1 with Sharpa hands learns to put IKEA children's furniture
together with RL from generated start states. This page sums up the simulation work up to that point. **No assembly
policy has been trained yet, and no robot hand has put a part together.** In every assembly check below a scripted force
moves the parts.

<img src="../media/furniture/contact_sheet.png" width="420" alt="The six pieces of furniture: loose parts and assembled">

## What changed since the fork

| | Original (`g1_utter/`, unchanged) | This fork (`fad_sim/`) |
|---|---|---|
| Simulator | MuJoCo / MuJoCo Warp | Newton 1.6.1, which runs MuJoCo Warp inside |
| Furniture | UTTER table | UTTER table and stool; MAMMUT stool, chair, table, round table |
| UTTER thread | convex pieces, or the helical rule | the same two, and an SDF mesh as an option (decisions 005, 006) |
| Other joints | - | push until it clicks, hammer home, double-ended screw (decision 007) |
| Robot scene | G1 + Sharpa at the table | the same scene on Newton, checked with the real robot model (decision 003) |
| Checks | test scripts | gates G0-G6 in `bench/gates.yaml`, CPU checks on every PR, results in `bench/results/` |

No public CAD of this furniture exists. All pieces are built in code from the IKEA product pages and assembly
instructions; what is an estimate is marked in [furniture.md](furniture.md).

## Problems found and fixed

| Problem | Fix | PR |
|---|---|---|
| SDF threads jammed (531 of 576 seated): the ridges ended in a flat ledge | ridges end in a wedge: 576 of 576 | [7](https://github.com/wxxng/g1_utter_assembly/pull/7) |
| With four legs screwed in, contacts were dropped with only a printed warning, and worlds diverged | larger contact buffers, and a run that drops contacts no longer counts | [18](https://github.com/wxxng/g1_utter_assembly/pull/18) |
| Parts of the MAMMUT pieces that went in slightly crooked jammed (stool legs: 224 of 512 went in) | a caught part is drawn onto its socket axis: 512 of 512 | [24](https://github.com/wxxng/g1_utter_assembly/pull/24) |

## What was checked on the GPU

All on one RTX 4090, mostly one run per check, so read these as first evidence and not as success rates. "Worlds" are
independent copies of the scene that are simulated at the same time, each with a slightly different start.

| Check | Result | Source |
|---|---|---|
| UTTER table: one leg screwed in, 1024 worlds | 1023 seated | `g0_g2_g3_gpu_2026-12-20.json` |
| UTTER table: four legs in, flipped, stood up, lifted, 64 worlds | 256 of 256 legs hold | `g0_g2_g3_gpu_2026-12-20.json` |
| UTTER table: deepest overlap of the threads, 2 N push | 0.52 mm (limit 0.6 mm) | `g4_penetration_gpu_2026-12-20.json` |
| UTTER stool: one leg screwed in, 1024 worlds | 1024 seated at 10 s | `furniture_gpu_2026-12-21.json` |
| UTTER stool: four legs in, flipped, stood up under 343 N, 256 worlds | all stand | `furniture_gpu_2026-12-21.json` |
| MAMMUT pieces: every joining step, 512 normal cases each | all go together | `furniture_gpu_2026-12-21.json` |
| MAMMUT pieces: wrong yaw, weak push or screw turned backwards | none goes together; 2 of 256 hammered chair legs diverge | `furniture_gpu_2026-12-21.json` |
| MAMMUT pieces: 343 N on top, then 50 N pulling a leg, 1024 worlds | no part comes loose | `furniture_gpu_2026-12-21.json` |
| G1 + Sharpa at the UTTER table, holding still for 2 s, 1024 worlds | no divergence, 217k physics steps/s, 11.6 GB | `w2_scene_gpu_2026-12-21.json` |

The `.json` files are in `bench/results/`. The run folders are on RLLab under `/data2/woongchan/FAD/runs/`.

## How to run it

```bash
pip install -r requirements-newton.txt                                   # Python 3.12
python -m fad_sim.thread.gates g2 --device cuda:0 --nworld 1024          # UTTER table, one leg per world
python -m fad_sim.thread.gates g2 --product utter_stool --device cuda:0
python -m fad_sim.couple.gates --product mammut_stool --device cuda:0    # also mammut_chair, mammut_table, mammut_table_round
G1_SHARPA_DIR=<robot folder> python -m fad_sim.scene.newton_scene --device cuda:0 --worlds 1024 --steps 2000
```

The G1 and Sharpa meshes are licensed and are not in this repository.

## Known limits

- Thread sizes, clearances, masses and push forces are estimates; nothing was measured on real furniture.
- A loose leg knocked by a hand can spin up until its world diverges. RL tasks should end the episode when a part spins
  faster than about 50 rad/s and reset worlds with a non-finite state (decision 003).
- A part pushed too weakly still creeps in slowly, so a very long weak push can seat it.
- The MAMMUT chair legs need a hammer, as in the IKEA instructions. That may be left out of the first RL tasks.
- 1024 worlds of a MAMMUT table fit a 24 GB GPU; 4096 did not.
- Not checked on the GPU yet: the Isaac Lab touch task and PPO with the real robot model.

## Not on `dev` yet

- [PR 10](https://github.com/wxxng/g1_utter_assembly/pull/10): start states for the UTTER table. They were made with a rebuilt robot model and are
  being redesigned for the real one.
- [PR 2](https://github.com/wxxng/g1_utter_assembly/pull/2), [PR 3](https://github.com/wxxng/g1_utter_assembly/pull/3), [PR 4](https://github.com/wxxng/g1_utter_assembly/pull/4): thread calibration
  against a real UTTER, more gate checks, and UTTER variants. They predate the current code and need an update.

## Next

1. Start states that fit the real robot model.
2. Agree on the skills (for example pick up, align, screw or push in, turn over).
3. Build the assembly RL task on `fad_sim/scene` and train the first skill.
