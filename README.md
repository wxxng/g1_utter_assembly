# G1 UTTER Assembly

> **This is a fork.** It adds a Newton port, five more pieces of furniture and GPU checks in `fad_sim/`: see [docs/status.md](docs/status.md). The text below describes the original `g1_utter/` code.

A MuJoCo model of the IKEA UTTER children's table whose four legs **screw into the tabletop**, plus a helical (screw) coupling that makes the thread catch, advance and seat in simulation. It is the starting point for humanoid furniture assembly in simulation (a Unitree G1 with a dexterous hand), in the setting of the IROS 2026 Humanoid IKEA Assembly Challenge.

![convex threads film](media/convex_threads.gif)

Film (28 s): [`media/convex_threads.mp4`](media/convex_threads.mp4). It shows the G1 at the work table, a leg screwed into the upside-down top by contact between convex thread pieces (full view, section, collision pieces), the assembled table lifted, flipped and set on its legs, and 1024 G1 worlds stepped together on one GPU.

![helical coupling demo](media/helical_demo.gif)

Helical coupling demo: [`media/helical_demo.mp4`](media/helical_demo.mp4)

In the demo a floating "hand" lowers each leg onto a corner socket. When the thread catches, the hand lets go and a speed-limited torque about the socket axis screws the leg in. Pushing alone does not insert a leg: it has to be turned. At the end the whole table is lifted by one leg to check that the joints carry the load.

| | leg 0 | leg 1 | leg 2 | leg 3 |
|---|---|---|---|---|
| thread caught | yes | yes | yes | yes |
| axis offset at catch | 0.16 mm | 0.04 mm | 0.09 mm | 0.10 mm |
| turns to seat | 4.34 | 4.34 | 4.34 | 4.34 |
| twist time (1 turn/s) | 4.96 s | 4.96 s | 4.96 s | 4.96 s |
| still seated when the table is lifted by leg 0 | yes | yes | yes | yes |

Numbers come from `media/helical_demo_log.json`. Under the lift load the leg sags about 0.6 mm along the axis.

## Status

- [x] Procedural UTTER table: free tabletop, four free legs, threaded sockets (`g1_utter/asset.py`)
- [x] Helical coupling with catch, advance, seat and release (`g1_utter/helical.py`, MuJoCo CPU)
- [x] Batched helical coupling on MuJoCo Warp, one weld per leg-socket pair (`g1_utter/helical_batch.py`)
- [x] Contact-resolved threads from convex pieces, CPU and GPU (`g1_utter/thread_convex.py`)
- [x] Unitree G1 with Sharpa hands at the table, legs side by side on the right (`g1_utter/robot.py`)
- [x] Batched RL environment with a "touch the tabletop" reward and PPO wiring (`g1_utter/env_touch.py`, `scripts/train_touch.py`)
- [x] Flip check: four screwed-in legs stay seated when the table is lifted, flipped and stood up (`tests/test_flip.py`)
- [ ] Tasks: pick leg, insert, twist to tighten, flip the table

## Quick start

```bash
pip install -r requirements.txt          # mujoco, numpy, pillow; ffmpeg must be on PATH for the video
python -m g1_utter.asset                 # regenerate assets/utter/utter.xml and meshes
python scripts/demo_helical.py           # writes media/helical_demo.mp4 and media/helical_demo_log.json
```

The G1 scene needs the G1 + Sharpa hand meshes, which are not in this repository. Put them in `../robot_src/g1_sharpa` or point `G1_SHARPA_DIR` at them.

To look at the model interactively: `python -m mujoco.viewer --mjcf assets/utter/scene.xml`.

## The table model

No public 3D model of UTTER exists, so the table is built from primitives and a few generated meshes.

| Item | Value | Source |
|---|---|---|
| Overall size | 58 × 42 × 43 cm | IKEA product page |
| Mass | 1.6 kg total (top 1.0 kg, legs 0.15 kg each) | total from IKEA; the split is estimated |
| Material | reinforced polypropylene | IKEA product page |
| Legs | 38.4 cm long, tapered from 3.6 cm to 2.4 cm diameter | estimated from the assembly instructions and challenge-dataset camera frames |
| Thread | 29 mm diameter, 4.5 mm pitch, 20 mm travel (about 4.4 turns), right-hand | estimated from the assembly instructions (about five visible turns) |
| Underside | 3.5 cm rim, X ribs, 5.2 cm corner bosses | estimated from challenge-dataset camera frames |

Frames (see the docstring in `g1_utter/asset.py`):

- `top`: origin at the centre of the table surface, +z is the surface normal. Rim, ribs and bosses hang below. In `scene.xml` the top starts upside down on the floor, as in the challenge.
- `socket{k}`: one child body of the top per corner, at the socket mouth, +z pointing into the socket.
- `leg{k}`: origin at the foot, +z toward the threaded stub. The site `leg{k}_tip` marks the stub tip.

Collision geometry is all convex: the socket wall is a ring of 16 boxes with 1 mm radial clearance around the stub. Each leg shaft is a convex truncated cone. The visible thread ridges are visual-only meshes.

## Helical coupling

Threads are not resolved by contact. The coupling works in three steps:

1. **Free.** The leg is a free body and touches the socket only through contact.
2. **Catch.** The thread catches when three conditions hold together:
   - the stub tip is 0–4 mm inside the socket mouth;
   - the leg axis is within 6° of the socket axis;
   - the tip is within 2.5 mm of the axis.

   The leg is then welded to the `socket{k}` follower body. The follower's slide and hinge joints are tied by a joint equality, `slide = pitch / (2π) · hinge`. The leg is left with one degree of freedom: turning moves it along the axis.
3. **Seat and release.** The slide range `[0, travel]` ends at the seat. Turning the leg back out to the mouth drops the weld, and the leg is free again.

Both constraints are switched with `MjData.eq_active`. Two parameters matter:

- **Follower inertia.** The follower bodies carry 20 g. With a near-zero mass the soft constraint becomes far too compliant, and the leg slides in without turning.
- **Thread stiffness.** The thread equality uses an explicit stiffness (`solref="-1e7 -6000"`) for the same reason.

Thread friction is a single `frictionloss` (0.03 N·m) on the follower hinge. The real hand-tightening torque has not been measured.

## Coupling modes

`python -m g1_utter.robot <mode>` writes `assets/scene_g1/scene_g1{,_convex,_simple}.xml`; the RL env takes `coupling=`.

| mode | how the thread works | GPU |
|---|---|---|
| `helical` | catch rule + weld + slide/hinge equality (above) | yes: 16 pre-made welds `catch{k}_{j}`, relpose written per world into `eq_data` |
| `convex` | real contact between thread ridges cut into convex pieces | yes, plain MJWarp contact |
| `simple` | no thread (legs only collide) | yes |

### Convex threads

Following [Quincaillerie](https://primvaria.com/quincaillerie/) and Blind Precise Assembly, each thread ridge is cut into one convex hull per 20° of helix. A helix is invariant under rotate + advance, so each side needs one 8-point mesh, placed many times (77 pieces per leg, 85 per socket). The trapezoid profile leaves 0.3 mm radial and 0.2 mm axial clearance. Three details matter:

- **Centring.** The leg core touches the female crests and the male crests touch the bore wall (both on the thread collision bit). Without them a leg tips 3 mm sideways at the mouth, where the female ridge does not go all the way round yet, and cross-threads.
- **Lead.** The free end of each ridge (male at the tip, female at the mouth) is a wedge. Two blunt ends meeting face to face push only along the tangent, and about 20 % of start angles jammed after one turn. With the wedges a sweep of 4 sockets × 36 start angles seats 144 / 144 (CPU).
- **Contact buffers.** An engaged leg gives a few hundred broadphase pairs. MJWarp needs `nconmax` ≈ 1024 per world. At 320 the broadphase overflows, contacts are dropped, legs pass through the top and some worlds go NaN.

- **Stiffness.** The pieces use `solref` 0.0015 (time constant, s). At 0.004 a leg hops one ridge when the flipped table is set down on it. At 0.0015 none hop, and about 3 % of start angles jam at the mouth. This needs dt 1 ms: MuJoCo clamps `solref` to 2 × dt, and at dt 2 ms a leg can come out in the flip.

**Flip test.** `python tests/test_flip.py` screws all four legs in, then a mocap grip welded to the top lifts it 0.55 m, turns it over, sets it on its legs, lets go, grabs it again and lifts it 0.3 m. Pass means every leg stays within 1 mm of the seat and unscrews less than 10°. At `solref` 0.0015 and dt 1 ms the least-seated leg is 21.43 mm deep (seat 21.5 mm) and the largest unscrew is 1.5°.

`scripts/film_record.py` (1024 worlds, RTX PRO 6000, torque + push controller from `tests/test_convex_thread.py`): 99.5 % of worlds seat within 2 s of sim time and stay seated to 6 s, with no NaN. The 5 worlds that do not seat back out of the mouth. Measured throughput of the UTTER-only scene: 134k physics steps/s at 1024 worlds, 183k at 4096. In the full G1 scene (`--scene`, G1 held in its home pose, dt 1 ms) 1024 worlds run at 105k physics steps/s (105× real time) and 98 % seat within 2 s, with no NaN.

## Throughput (full G1 scene, touch env)

AI cluster, one RTX PRO 6000, a shared node, so the numbers are noisy. 5 physics steps (dt 4 ms) per env step, CUDA graph.

| coupling | 1024 worlds | 4096 worlds | 8192 worlds |
|---|---|---|---|
| helical | 12.5k env steps/s | 44.6k (223k physics steps/s, ~890× real time) | 31.2k |
| simple | 22.5k | 32.7k | 41.9k |

The convex row has to be re-measured with the larger contact buffers and dt 1 ms. These numbers were taken before a fix in `robot.py`: the visual thread meshes of the table (`socket_thread`, `leg_thread`) were turned into colliders when the table was attached to the G1 scene, and their convex hulls closed the socket bores. Regenerate the scenes (`python -m g1_utter.robot <mode>`) if you built them before.

## Film

`scripts/film_hero_g1.py` records one leg screwed in inside the G1 scene (MuJoCo CPU, dt 1 ms). `scripts/film_record.py` records the batch on MJWarp, and `scripts/film_render_g1array.py` draws all of its G1 worlds in one shot (one model, per-world geoms added to one scene and shifted to a grid). `scripts/film_render.py` renders the clips (`--g1` for the G1 scene, MuJoCo EGL; on a GPU node the whole set takes under a minute). The cut and assembly were done in a separate HyperFrames project.

## Known limitations

- Dimensions other than the overall size and mass are estimates.
- The thread friction and hand-tightening torque are not measured from a real UTTER.
- Signed-distance-field threads (MuJoCo SDF plugins) were tried and dropped: on MJWarp the leg passed through.

## References

- [IKEA UTTER children's table](https://www.ikea.com/us/en/p/utter-childrens-table-indoor-outdoor-white-60357737/) (product page and assembly instructions)
- [Humanoid IKEA Assembly Challenge, IROS 2026](https://humanoid-ikea-assembly-challenge.github.io/)
- [G1 teleoperation dataset for the challenge (LeRobot format)](https://huggingface.co/datasets/BitRobot/G1_WBT_Dex1_Building-Children-Table)
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)

This project is not affiliated with IKEA or with the challenge organizers. The table geometry is an approximation built from public information.
