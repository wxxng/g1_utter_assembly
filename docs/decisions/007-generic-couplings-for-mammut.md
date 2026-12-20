# 007. Generic screw and press-fit couplings for the MAMMUT pieces

- Date: 2026-12-20
- Status: proposed (plan approved by the user 2026-12-20: reuse the thread work, model press-fit/snap joints)
- Evidence: `tests/newton/test_couple_cpu.py`, `tests/newton/test_mammut_cpu.py` (CPU, one run each, estimates)

## Question

The MAMMUT pieces join by a double-ended metal screw (tables), push-fit legs that click (stool), legs hammered home
(chair), a backrest that clicks into slots (chair) and press-on foot caps. How should these be simulated?

## Decision

1. One mechanism for all of them, `fad_sim/couple/joint.py`, generalising the helical primitive mode (006): a
   follower (slide + hinge) on the host part per socket, a lip, a catch gate on the male tip, a weld at catch.
   Kinds: `screw` (thread equality) and `press` (keyed; slide frictionloss = press force; optional second force past
   a stage depth; lock equality at the seat for a click).
2. The MAMMUT screw uses the `screw` kind, not contact threads. Its thread is small (8 mm, 3 mm pitch, about 9 turns
   per end): convex pieces would need about 160 pieces per thread, and there is no measured geometry to justify it.
3. Press force is a slide frictionloss with a stiff dof solref (0.002 s). With MuJoCo's default (0.02 s) the
   frictionloss creeps: a 20 N push went through a 40 N joint on the toy test.
4. The UTTER helical mode (`fad_sim/thread/helical.py`) is left unchanged; the UTTER pieces keep convex threads as the
   default (005).

## Consequences

- Insertion force, click and hammer are parameters (estimates in `docs/furniture.md`), not contact results. A part
  cannot be pushed in at the wrong key yaw, and a clicked part does not come out.
- Contact still guides the parts (bores, slots, cap skirts); the coupling only takes over once the tip is coaxial
  in the mouth.
- After a release a socket re-arms only once the tip has left the mouth by 2 mm (no catch / release chatter).

## Revisit when

- insertion forces are measured on the real furniture, or
- the RL policy exploits the catch gate (e.g. catches at the edge of the window and jams).
