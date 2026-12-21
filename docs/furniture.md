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
| seat | solid slab 5 cm thick, flat underside with the 4 socket holes | PDF step 1 shows a solid disc; thickness estimated from the drawing |
| legs | 25.7 cm body + 3 cm peg (r 12.5 mm), bulb up to r 30 mm, splay 15 deg | splay from W 35 cm vs seat 30 cm |
| sockets | radius 8.5 cm, mouth centre 4.4 cm under the surface (recessed 6 mm so the tilted bore stays inside the slab) | PDF drawing |
| press force | 20 N to click (user decision 2026-12-21, not measured; randomise 10 to 40 N for RL), key +-15 deg | product reviews are mixed ("easy to assemble" vs "legs take so much effort", "wiggle legs whilst pushing down"); ordinary snap connections are in the 15 to 70 N range |
| masses | seat 0.55 kg, legs 0.12 kg | package 1.11 kg |

## MAMMUT chair

- Source: article 403.653.71, 39 x 36 x 67 cm, seat height 30 cm, package 45 x 39 x 13 cm 2.09 kg; PDF AA-2022673-2
  (AA-18764-8 is an older near-identical version).
- Joints: 4 press-on foot caps; 4 legs pushed in by hand, then hammered home (two-stage press + click, keyed to the
  arrow); backrest slid into 3 seat slots until it clicks (one press coupling on the middle slat, keyed).

| Quantity | Value | How |
|---|---|---|
| seat | 36 x 33 cm solid slab 6.5 cm thick, leg holes in the flat underside, 3 backrest slots | product size 39 x 36 incl. rounding; PDF step 1 shows a solid seat |
| legs | 23 cm body, r 19 -> 30 mm, 3.5 cm peg r 15 mm, at (+-13, +-11.5) cm | PDF drawing |
| hammered legs | 30 N by hand to 15 mm, then 400 N (needs hammer blows) | PDF step 2 (push) and step 3 (hammer) |
| backrest | 3 slats 32 x 20 mm at x = 0, +-8 cm, 3.5 cm into the seat, 30 N to click, key +-1 deg | PDF steps 4-5; the key is tight because the side slats must line up with their slots |
| foot caps | cup r 22.5 mm, 14 mm high, on a 10 mm stub r 18 mm, 20 N to click | PDF step 1 |
| masses | seat 0.75, backrest 0.5, legs 0.16, caps 0.01 kg | package 2.09 kg |

## MAMMUT table

- Source: article 503.651.77, 77 x 55 x 48 cm; packages top 77 x 55 x 5 cm 3.22 kg, legs 75 x 10 x 10 cm 1.29 kg;
  PDF AA-263648-5.
- Joints: a double-ended metal screw #115908 per leg: stage 1 screws its short end into the leg top, stage 2 turns
  the leg with its screw into the top (two screw couplings, the screw is a separate body with two tips); then 4
  press-on foot caps. Once stage 1 is seated, turning the leg drives the screw through the stage-1 slide limit, as
  the hex collar does on the real part.

| Quantity | Value | How |
|---|---|---|
| screw #115908 | M8-like, pitch 3 mm, 27 mm into the top, 25 mm into the leg, hex 13 mm AF x 6 mm | measured on PDF page 2 assuming the hardware is drawn 1:1 (13 mm hex is the standard M8 size) |
| thread friction | 0.01 N m | UTTER value scaled by thread radius |
| screw inertia | floor 1e-5 kg m^2 (real axial ~2e-7) | numerical: a hand speed loop at dt 1 ms is unstable on 2e-7 |
| legs | 42.5 cm, r 20 -> 31 mm, at (+-31, +-20) cm | PDF drawing, H 48 cm |
| top | solid slab 5 cm thick, screw holes in the flat underside with a counterbore for the hex | package height 5 cm; PDF step 2 shows a solid top |
| foot caps | as the chair | PDF step 3 |
| masses | top 3.0 kg, legs 0.27 kg, screws 25 g, caps 10 g | packages |

## MAMMUT round table

- Source: article 105.819.94, dia 85 cm, H 48 cm; packages top dia 87 x 5 cm 4.12 kg, legs 82 x 10 x 10 cm 1.53 kg;
  PDF AA-62561-6 (same screw #115908).
- Joints: as the MAMMUT table, with 5 legs.

| Quantity | Value | How |
|---|---|---|
| legs | 5 at radius 32 cm, otherwise as the table | PDF drawing |
| masses | top 3.85 kg, legs 0.27 kg | packages |

## Assembly videos

`MUJOCO_GL=osmesa python scripts/render_assembly.py --product <name>` writes `media/furniture/assembly/<name>_assembly.mp4`
for each of the six products. The joining phases are simulated on the CPU with the same couplings and scripted hand
as the CPU tests (push until click, hammer pulses, screwing at 1 rev/s; screwing is shown sped up). Carrying a part
from the floor to its socket and turning the assembly over are scripted poses without physics: there is no robot or
hand model in these videos.

## GPU checks

`python -m fad_sim.couple.gates --product mammut_stool --device cuda:0 --nworld 1024` checks a MAMMUT product in many
worlds, each with its own parts, start pose and push; half of the worlds must not go together (push too weak, wrong yaw,
screw turned backwards). `python -m fad_sim.thread.gates g2|g3 --product utter_stool [--load 343]` does the UTTER stool.
Results: `bench/results/furniture_gpu_2026-12-21.json` (RTX 4090, one run each, no robot). Known limits:

- A MAMMUT leg held at a wrong yaw and hammered with 3000 N blows diverges now and then (2 of 256 chair legs).
- Friction creeps: a part pushed at 0.4-0.8 x its press force slides on by about 0.1-0.25 mm/s, so a long weak push seats it.
- 4096 worlds of a MAMMUT table do not fit a 24 GB GPU with these settings (6144 constraint rows per world); 1024 do.
