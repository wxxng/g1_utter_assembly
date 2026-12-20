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
