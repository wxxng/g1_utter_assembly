# 005. Convex threads stay the default; SDF threads are an option

- Date: 2026-12-20
- Status: accepted for now (user decision, 2026-12-20)
- Evidence: `bench/results/g1_sdf_wedge_gpu_2026-12-20.json` (G1 at f88f357), `bench/results/sdf_lead_diagnosis_2026-12-20.json` (933f5e8). RTX 4090, 576 hand-drive cases per run.

## Question

Newton can collide a continuous thread mesh through an SDF (backend `newton_sdf`), as Play2Perfect does for its
screw thread and hole. Should the UTTER threads switch from convex pieces to SDF?

## What was measured

| | Convex pieces (`mujoco`) | SDF (`newton_sdf`) |
|---|---|---|
| G1 seated | 576/576 (1 run) | 576/576, 576/576 (2 runs) |
| Physics steps/s, 144 worlds | 52.7k | 47.7k, 47.6k |
| Mempool peak | 1.25 GB | 0.42 GB |

SDF first seated only 531/576. The cause was the mesh, not SDF contact: its ridges ended in a flat ledge at the mouth.
Ending them in the wedge of the convex pieces removed the stalls. Finer voxels, a smaller contact gap and larger
contact buffers did not help; lower friction and 1 mm axial clearance did, but they change the physics or the fit.

## Decision

1. Convex pieces stay the default. They are slightly faster, and G1 passed on them first.
2. SDF stays selectable with `--backend newton_sdf`, on the screwed thread and hole only. Everything else keeps
   primitives and hulls.
3. `newton_hydro` is not used: 2.6k steps/s and 18.6 GB at 36 worlds (933f5e8, hydro36 runs).

## Why not SDF now

SDF pays off when a part comes with a real CAD mesh or is hard to cut into convex pieces. UTTER has no public CAD, and
its thread dimensions are estimates, so both backends are generated from the same estimated numbers.

## Revisit when

- new furniture comes with CAD or scan meshes, or
- a robot hand turns the leg (both backends were only tested with the scripted hand drive).
