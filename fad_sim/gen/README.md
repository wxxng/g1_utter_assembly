# fad_sim/gen: UTTER asset variants and automatic checks (W5)

Generates variants of the UTTER table along the axes in [`axes.yaml`](axes.yaml) and runs
executable checks on each, in the spirit of HolidayFactory (Conformance / Collider /
Articulation / Interaction checks on agent-built assets) and Flexion FUSE (combine
variation axes to grow the set). A variant that fails any check is kept in the report with
its failure code and left out of the accepted set.

```bash
python -m fad_sim.gen.selftest                                   # G7: checks catch injected defects (CPU, ~10 s)
python -m fad_sim.gen.validate --n 1000 --nominal --workers 4 \
    --out bench/results/w5_variants_<date>.json                  # report (.json + .md)
```

## How a variant is built

`build.py` reuses `g1_utter/asset.py` and `g1_utter/thread_convex.py` without editing
them: it swaps the variant's numbers into their parameter dicts for one build, writes the
MJCF and meshes to a temp folder and returns the "convex" coupling scene of
`tests/test_convex_thread.py` (top upside down on the floor, four free legs, convex thread
pieces). The nominal variant compiles to exactly the upstream model (same geoms, sizes,
masses, friction, solref).

## Axes

Thread radial and axial clearance, thread and part friction, leg and top mass, top length
and width, socket (boss) offsets, top pose on the floor (yaw, x, y), and the leg's start
state (yaw, tilt, lateral offset, which socket, which leg). All ranges are estimates until
W4's real2sim measurements arrive; update `axes.yaml` then.

## Checks (`checks.py`, thresholds fixed in the file)

| check | pass when |
|---|---|
| conformance | footprint, socket centres, leg length and masses match the spec (0.1 mm, 0.1 %); bosses inside the top; thread ridges overlap radially; the stub fits the socket |
| collider | equal thread-piece counts on every leg and socket; every collision mesh has a convex hull; no contact deeper than 0.1 mm in the initial layout |
| articulation | exactly 5 free joints (top, 4 legs), 5 kinematic trees, no actuators, no active equality, sockets fixed to the top |
| idle | zero action, 0.5 s settle then 2 s: every free body moves < 0.5 mm (same bound as G5) |
| interaction | torque + push controller of `tests/test_convex_thread.py` on one leg/socket: tip on the socket axis (< 1 mm), seated (tip depth > stub length - 1.5 mm, not past it by 1 mm) within 8 s, advance per relative turn within 5 % of the pitch |
| hold | after seating, zero action for 2 s: depth loss < 0.5 mm |

Interaction also logs the largest contact penetration while screwing (input for W3's G4).

## Backends

Only MuJoCo CPU exists now (`build(v, backend="mujoco")`). When W1's Newton assets land in
`fad_sim/assets/`, add a `newton` branch to `build.build()` that returns the compiled
MjModel of the MJWarp solver and the same checks apply; idle / interaction then need a
batched stepper.
