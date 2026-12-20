# 004. The helical coupling can run on Newton; keep it as a second mode

- Date: 2026-12-18
- Status: proposed (W1, needs the user's OK with the PR); the helical mode itself is in [006](006-helical-primitive-mode.md)
- Evidence: `tests/newton/spike_helical_weld.py` (CPU, MJWarp kernels on the CPU device, newton 1.6.1, mujoco-warp 3.12.0)

## Question

The plan's risk table says the helical mode might not work on Newton: `g1_utter/helical_batch.py` switches a weld
`catch{k}_{j}` on and off per world (`eq_active[world, eq]`), writes that weld's relpose per world
(`eq_data[world, eq]`), and switches the slide-hinge thread coupling per world. Newton needs the same model
structure in every world and reads `model.mujoco` options only when the solver is built. If those per-world
writes do not work, the helical ablation and reset states built as `slide = pitch / 2pi * theta` are blocked
on Newton.

## What the spike shows

A 2-world model with the structure of one socket of `utter.xml` (static base, slide body, hinge body =
follower, free leg, a weld follower-leg, and a `slide = pitch/2pi * hinge` coupling as a Newton mimic
constraint, which SolverMuJoCo turns into a MuJoCo joint equality). Zero gravity. Run-verified on CPU,
commit of this PR, 2026-12-18, one run (deterministic, so one run is enough for the yes/no answers):

| Check | Route | Result |
|---|---|---|
| Weld on in world 0 only | Newton attributes + `notify_model_changed(CONSTRAINT_PROPERTIES)` | world 0 leg held 0.1000 m from the follower; world 1 leg untouched at 0.300 m |
| Different relpose per world | same | world 0 keeps 0.100 m / 0 deg, world 1 goes to 0.0505 m / 90.0 deg |
| Thread coupling on in world 0 only | `model.constraint_mimic_enabled` + notify | world 0: slide 1.143 mm for 1.614 rad = 0.708 mm/rad (pitch/2pi = 0.716, 1.1 % low, soft constraint); world 1: hinge turns 5.6 rad, slide 0.000 mm |
| Direct writes as `helical_batch.py` does | `solver.mjw_data.eq_active`, `solver.mjw_model.eq_data` | world 0 relpose rewritten to (0, 0.080, 0) and held under a 0.2 N pull; world 1 weld switched off and its leg pulled 0.15 m away |

`mjw_model.eq_data`, `mjw_model.eq_solref` and `mjw_data.eq_active` already carry a world dimension in
Newton's MJWarp model (`eq_data` shape `[nworld, neq, 11]`), so `expand_eq_data()` from `helical_batch.py`
is not needed on Newton.

## Decision (proposed)

1. Port the helical mode to Newton as a second coupling mode next to the convex threads, in a later W1 PR
   (`fad_sim/thread/helical.py`): socket follower = slide body + hinge body, 16 pair welds, the thread
   coupling as a mimic constraint with a stiff `eq_solref`, catch / release logic from `helical_batch.py`
   as Warp kernels.
2. Use one route for run-time changes: direct writes into `mjw_data.eq_active` / `mjw_model.eq_data`
   (as upstream). They are plain array writes, so they work between CUDA-graph launches. Do not mix them with
   `notify_model_changed(CONSTRAINT_PROPERTIES)`, which rewrites both arrays from the Newton attributes.
3. Reset states for the convex mode do not depend on this: they can still be made by unscrewing a seated leg.

## Caveats

- Newton 1.6.1 has no public call to add a weld equality from code: the spike and the G3 flip runner use
  `newton._src.solvers.mujoco.equality._add_equality_constraint` (the function MJCF import uses). A pin bump
  may move it; the CPU CI job `newton-helical-spike` will catch that.
- The default equality `solref` (0.02 s) lets the slide lag a fast-turning hinge (0.30 mm/rad at 6 rad/s in a
  first try); `utter.xml` uses a stiff coupling. The spike sets 0.002 s per world through `mjw_model.eq_solref`.
- In world 1 the same +z torque turned the hinge by -5.6 rad (world 0: +1.6 rad). The coupling-off check only
  needs the hinge to turn with the slide still, so this was not chased; it may be the weld relpose convention
  (which body the relpose is expressed in) and must be pinned down before the catch logic is ported.
- Not tested here: CUDA-graph capture (the spike runs on CPU) and the full UTTER helical scene.
