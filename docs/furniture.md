# Furniture assets: IKEA UTTER and MAMMUT children's furniture

The pieces are built in code from dimensions (no public CAD exists). Sizes come from the IKEA product pages
(site-verified 2026-12-20), joints and part counts from the assembly PDFs, everything else is an estimate (label:
estimate; nothing below was measured on the real furniture). Collision geometry is convex (boxes, cylinders, convex
hulls). Package weights include packaging, so part masses are set somewhat lower.

## UTTER stool

- Builder: `fad_sim/assets/utter.py` (`load_product("utter_stool")`), params `assets/utter_stool/utter_stool_params.json`.
- Source: article 503.577.85, seat 28 x 28 cm, H 27 cm, package 28 x 28 x 7 cm 0.62 kg; assembly PDF AA-1891968-1.
- Joint: the UTTER table's threaded legs (convex / SDF / helical backends), 4 corner bosses.
- CPU check: `tests/newton/test_utter_stool_cpu.py [--backend helical|mujoco]`.

| Quantity | Value | How |
|---|---|---|
| thread, leg radii, boss, socket | same as the UTTER table | the stool PDF shows the same leg end and boss |
| boss inset | 2.8 cm from each edge (boss_xy 0.112 m) | same inset as the table |
| leg length | 22.4 cm (H 27 cm - boss 4.6 cm) | from H |
| masses | seat 0.40 kg, legs 0.09 kg each | package 0.62 kg; leg mass scaled by length |

## MAMMUT pieces: builder, joints and start states

- Builder: `fad_sim/assets/mammut.py` (`add_mammut(builder, load_mammut(name))`), params `assets/mammut/<name>_params.json`.
- Joints use the generic couplings of `fad_sim/couple/joint.py` (decision 007): a follower (slide + hinge) on the host
  part per socket and a lip that blocks the tip until the coupling catches, then
  - **press**: keyed, the slide resists with frictionloss = press force (a second, larger force past a stage depth
    for hammered joints), a lock equality at the seat for the click (no release);
  - **screw**: thread equality `slide = pitch / 2pi * hinge`, seated at the slide limit, released by turning out.
- Start state: the seat or top upside down on the floor (as in the instructions), loose parts in a row beside it.
  `MammutHandles.assembled_seats()` + `fad_sim.couple.joint.seat_parts()` give the assembled piece or any partial
  assembly (a subset of the entries), for reset-state generation.
- CPU check: `tests/newton/test_mammut_cpu.py --product <name>`. Stills: `scripts/render_furniture.py`
  (`media/furniture/`).

## MAMMUT stool

- Source: article 705.819.91, seat dia 30 cm, H 30 cm, W 35 cm, package 30 x 30 x 12 cm 1.11 kg; PDF AA-70992-4.
- Joint: 4 splayed legs pushed into seat sockets until they click (press + click, keyed to the leg mark).

| Quantity | Value | How |
|---|---|---|
| seat | plate 12 mm, skirt 35 mm | PDF drawing |
| legs | 24 cm body + 3 cm peg (r 12.5 mm), bulb up to r 30 mm, splay 15 deg | splay from W 35 cm vs seat 30 cm |
| sockets | radius 8.5 cm, mouth 6 cm under the surface | PDF drawing |
| press force | 60 N to click, key +-15 deg | reviews say it needs force |
| masses | seat 0.55 kg, legs 0.12 kg | package 1.11 kg |
