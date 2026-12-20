# 006. Helical "primitive" thread mode on Newton: entry lip, thread-phase gate, screw joint

- Date: 2026-12-20
- Status: proposed (W1, user asked for it on 2026-12-20; GPU G1 comparison done, see below)
- Follows: [004](004-helical-mode-on-newton.md) (per-world weld toggles work on Newton)
- Evidence: `tests/newton/test_helical_cpu.py` (CPU, one deterministic run) and
  `bench/results/g1_helical_gpu_2026-12-20.json` (GPU, 22aa126, RTX 4090, job 3424110, one run per row)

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

## GPU G1 comparison (run-verified, 22aa126, RTX 4090, 144 worlds per batch, one run each, 2026-12-20)

| Backend | Seated / 576 | Physics steps/s | Mempool peak | Seated yaw mean (p05 / p95 / max abs dev) |
|---|---|---|---|---|
| helical, dt 1 ms, phase gate | 576 | 267k | 0.16 GB | 25.3 deg (-8.1 / 12.3 / 17.4) |
| helical, dt 1 ms, no phase gate | 576 | 334k | 0.16 GB | 179.0 deg (-161 / 161 / 179), i.e. spread over the circle |
| helical, dt 2.5 ms, phase gate | **400** (fails G1) | 163k | 0.16 GB | 45.4 deg (-19.5 / 18.3 / 145) |
| convex (`mujoco`) | 576 | 53.2k | 1.25 GB | 24.0 deg (-1.0 / 1.9 / 3.8) |
| SDF (`newton_sdf`) | 576 | 48.0k | 1.25 GB | 16.9 deg (-0.6 / 1.4 / 2.1) |

At 288 worlds (3 s, speed only): helical 487k vs convex 102k steps/s (4.8x). Helical is 5.0x convex at 144 worlds.
UTTER-only scene: in the full G1 scene the robot's contacts will take a larger share, so the ratio there is unknown.

Reading:
- The primitive passes G1 at dt 1 ms and is about 5x faster with an eighth of the memory, not the blog's 284x: our
  precise model is convex pieces, not a mesh SDF with hydroelastic contact.
- The phase gate does its job: the mean seated yaw is 25.3 deg vs convex 24.0 deg, while without it the seated yaw is
  arbitrary. The spread is wider than convex (max 17.4 vs 3.8 deg), so the +-12 deg window plus catch latency is the
  limit. The CPU claim of 1.1-3.3 deg held only for its four start yaws. A narrower window (or catching at the exact
  phase) is the follow-up if goals need it.
- SDF seats at 16.9 deg, 7 deg off convex; PHASE_OFFSET_DEG follows convex, the default.
- dt 2.5 ms is not usable as is (400/576, 176 cases not investigated), so no time-step gain is claimed.

## Decision (proposed)

1. Add `helical` as a third backend next to `mujoco` (convex, default) and `newton_sdf` (decision 005).
2. Use it the way the blog does: fast early RL on the primitive, then fine-tune on convex (or SDF). It is not a
   final model: tilt jams, cross-threading and friction-driven stalls cannot happen in it.
3. Judge it on the same G1 576-case gate, plus throughput and seated yaw against convex, on GPU
   (`bench/slurm/w1_g1_helical.sbatch`): passed at dt 1 ms (table above). Keep dt 1 ms for this mode.

## Caveats

- The lip's reaction goes to the slide link and through the park equality to the top, so it is a real contact; the
  thread load after catch goes through the weld and the thread equality.
- `newton._src.solvers.mujoco.equality._add_equality_constraint` is still private (decision 004).
- The coupling writes MJWarp arrays directly; the CPU MuJoCo path (`use_mujoco_cpu`) is not supported.
- `PHASE_OFFSET_DEG` (25 deg) came from one CPU run with two start yaws; the GPU convex mean over 576 cases is
  24.0 deg, so it stays.
