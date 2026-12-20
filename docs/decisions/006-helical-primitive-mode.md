# 006. Helical "primitive" thread mode on Newton: entry lip, thread-phase gate, screw joint

- Date: 2026-12-20
- Status: proposed (W1, user asked for it on 2026-12-20; GPU G1 comparison pending)
- Follows: [004](004-helical-mode-on-newton.md) (per-world weld toggles work on Newton)
- Evidence so far: `tests/newton/test_helical_cpu.py` (CPU, MJWarp kernels on the CPU device, newton 1.6.1,
  mujoco-warp 3.12.0, one run, deterministic)

## Question

Applied Intuition's post "Primitive simulation models for contact-rich RL" trains on a few boxes and kinematic
joints instead of dense thread contact, then fine-tunes on the precise model. For an M16 nut it keeps a switched
mouth lip, catches only inside a thread-phase window while the nut is turned, and then runs a coupled revolute +
prismatic joint (2 mm/rev). It reports 284x the throughput of its mesh-SDF baseline, 59.0 % zero-shot on SDF and
92.6 % after fine-tuning (blog numbers, not reproduced). Can UTTER use the same idea, and how should it relate to the
convex and SDF threads (decision 005)?

g1_utter already has a helical coupling (`g1_utter/helical.py`, `helical_batch.py`): catch by geometry (depth
0.5-4 mm, tilt < 6 deg, offset < 2.5 mm), weld, slide = pitch / 2pi * hinge. It has no lip (a misaligned stub
slides into the bore) and no phase window (it catches at any yaw), so a policy never has to turn the leg to find the
thread start, and a leg seats at a yaw that depends on where it was caught.

## What this adds (`fad_sim/thread/helical.py`, backend `helical`)

| Piece | How |
|---|---|
| Followers | per socket a slide link and a hinge link on the top (`add_utter(followers=True)`), 0.01 kg each |
| Lip | 8 mm disc on the slide link, face 1 mm inside the mouth, collides with the stubs only. Pushing alone does not insert a leg |
| Catch | tip 0-1.5 mm deep, tilt < 3 deg, offset < 1.5 mm, not turning out, and yaw within +-12 deg of the thread start for that depth |
| After catch | follower moved 1 mm deeper (lip clears the tip), weld at the current pose, park equality off, thread equality on |
| Release | slide < 0.2 mm and turning out: weld and thread off, park on |
| Seat | slide limit; tip stops 0.1 mm short of `stub_len` |

**Phase.** The convex ridges interleave when psi = 2 pi (d - stub_len) / pitch (mod 2 pi). A seated convex leg sits at
about +25 deg (`PHASE_OFFSET_DEG`, CPU, two start yaws, estimate). The gate adds that offset, so the four CPU start
yaws seat within 3.3 deg of it. A goal or reset state defined by seated yaw then means the same in both modes, which
matters for OmniReset-style goal errors taken modulo the thread phase.

**Catch window.** Tighter than g1_utter: the convex threads jam at about 4 deg tilt or 2.4-2.9 mm lateral offset at
the mouth (w1/g1-failure-analysis, b2e711c). A leg that would jam there should not catch here.

## Three findings on the way (CPU, 2026-12-20)

1. **Soft equalities on light followers.** MuJoCo regularises an equality by R = (1 - d) / d times the inverse weight
   of its DOFs at qpos0. The thread equality includes the hinge DOF (1 / 2e-5 kg m^2), so with utter.xml's solimp
   (0.98, 0.995) and stiffness solref, the slide gave way 0.68 mm under 2 N, and with solref 0.002 s the lip was
   pushed to the end of travel. Fix: slide armature 1 kg (adds 5e-7 kg m^2 of turning inertia through the coupling),
   solimp d = 0.9999 and solref 0.002 s on thread, park and weld.
2. **Hand speed loop.** The G1 hand drive (gain 0.05 N m s/rad, updated every 5 ms) overshoots on a leg that only
   has 4e-5 kg m^2 and no contact damping: the leg flipped between -12 and +14 rad/s. Hinge armature 1e-4 kg m^2
   makes it stable. With utter.xml's hinge friction 0.03 N m and damping 0.002 the leg turns at about 0.87 rev/s,
   as on the convex threads (about 0.9 rev/s). This is calibrated to the G1 fixture; RL with a real hand may want it
   lower.
3. **Larger time steps.** At dt 2.5 ms and 5 ms (controller still at 5 ms) a free leg resting on the lip turns
   slowly and some legs take more than 8 s to catch. The speed gain of this mode therefore comes from fewer contacts
   at dt 1 ms first; larger steps need a better hunt (lip friction, hand gains) and are not claimed yet.

## Decision (proposed)

1. Add `helical` as a third backend next to `mujoco` (convex, default) and `newton_sdf` (decision 005).
2. Use it the way the blog does: fast early RL on the primitive, then fine-tune on convex (or SDF). It is not a
   final model: tilt jams, cross-threading and friction-driven stalls cannot happen in it.
3. Judge it on the same G1 576-case gate, plus throughput and seated yaw against convex, on GPU
   (`bench/slurm/w1_g1_helical.sbatch`).

## Caveats

- The lip's reaction goes to the slide link and through the park equality to the top, so it is a real contact; the
  thread load after catch goes through the weld and the thread equality.
- `newton._src.solvers.mujoco.equality._add_equality_constraint` is still private (decision 004).
- The coupling writes MJWarp arrays directly; the CPU MuJoCo path (`use_mujoco_cpu`) is not supported.
- `PHASE_OFFSET_DEG` comes from one CPU run with two start yaws. The GPU run logs `final_yaw_deg` per case for every
  backend, which gives the better number.
