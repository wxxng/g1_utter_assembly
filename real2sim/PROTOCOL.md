# Measurement protocol: UTTER leg thread

Goal: the numbers `real2sim/fit.py` needs to fit the simulated thread. One person, one UTTER
set, about half a day. Every run is a condition the sim can replay exactly: start angle, axial
load, and drive speed or drive torque.

Conventions: angles and torques are positive in the tightening direction. Leg *k* always goes
into socket *k* (mark them 0–3 with a pen). The top lies upside down on the bench, as in the
challenge, so the sockets face up and the legs go in from above.

## 1. Equipment

Prices are list prices found on 2026-12-18 (sources at the end) or estimates where marked.

| need | recommended | price | notes |
|---|---|---|---|
| diameters, lengths | digital caliper, 150 mm, 0.01 mm resolution (e.g. Mitutoyo 500-196-30) | ~US$100–150 (budget calipers ~US$20–30 work, ±0.03 mm) | inside jaws for the bore |
| mass | kitchen / jewellery scale, 0.1 g | ~US$15–30 (estimate) | legs and top |
| torque, logged vs angle | **reaction torque sensor, 2 N·m**, under the top (e.g. ATO flange-to-square-drive, 0–20 mV) + HX711 24-bit ADC on an Arduino | sensor US$135 (0–20 mV, listed), HX711 ~US$10–15, Arduino ~US$25 | 80 Hz with the HX711 in fast mode; calibrate with a lever arm and known weights |
| alternative torque | digital torque screwdriver with USB, 0.5 or 2 N·m range (Imada DIS-RL05 / DIS-RL2, now DIR-RL) | not listed (estimate several hundred US$) | ±0.5 % FS; logs peaks well, check that it streams continuously before buying |
| drive at constant speed | NEMA 17 stepper with 5:1 planetary gearbox + driver + the same Arduino | ~US$40–60 (estimate) | the step count is the angle; couple it to the foot with a hex shaft in a hex sleeve so it does not carry axial load |
| angle without a motor | printed 10° dial on the foot + phone video at 120–240 fps | – | for hand-turned and spin runs |
| axial load | dead weights on a sleeve over the foot (slides freely), or a scale under the top | – | total axial load = leg weight + added weight |
| spin test | 3D-printed spool on the foot (radius 40 mm), thread, ball-bearing pulley at the bench edge, hanging masses 100–600 g | <US$20 | torque = m·g·r |

Minimum set: caliper, scale, phone, spool + masses. That gives dimensions and spin runs, which
already constrain friction and clearance. The torque sensor adds the torque-angle curves, which
separate the friction that scales with axial load (thread contact) from the part that does not
(`frictionloss`).

## 2. Dimensions (`dimensions.csv`)

Three trials of each, on every leg and socket. Rotate the part between trials.

| quantity | part | how |
|---|---|---|
| `thread_major_d` | leg | caliper outside jaws across the crests, at mid-stub |
| `thread_minor_d` | leg | core diameter between crests (thin jaw tips, or a wire across the groove) |
| `pitch_span` | leg | distance over 4 pitches, crest to crest, along one side; write `n=4` in the note |
| `thread_len` | leg | collar face to stub tip |
| `collar_d` | leg | collar (shoulder) diameter |
| `leg_len` | leg | foot to collar face |
| `mass` | leg | scale |
| `turns_to_seat` | leg | from the click (section 3.1) turn by hand until it stops; count turns to the nearest 1/8 |
| `bore_d` | socket | caliper inside jaws at the female crests |
| `socket_depth` | socket | depth rod, mouth to floor |
| `boss_d` | socket | outside of the corner boss |
| `top_mass` | top | scale (once) |

These map onto `utter_params.json` as written in `schema.dims_to_params`. The radial clearance
seen by the calipers is (`bore_d` − `thread_minor_d`) / 2; the fit uses it as a prior.

## 3. Torque-angle runs (`runs.csv` kind `torque_angle`)

### 3.1 Finding 0° (the click)

Set the leg on the socket mouth, square to the top. Turn it **backwards** (loosening) slowly
with light pressure until it drops with a click: the end of the leg's thread has passed the
end of the socket's thread. That pose is 0°. Mark the foot dial against a fixed mark on the
bench. The sim finds its 0° the same way (`rig.find_click`).

### 3.2 Runs

For each leg (0–3), start angle (45°, 135°, 225°, 315°: turned that far back from the click),
and axial load (5 N and 15 N):

1. Set the start angle. Add the weights (5 N total ≈ leg + 0.36 kg; 15 N ≈ leg + 1.38 kg).
2. Zero the torque sensor with the leg resting on the mouth.
3. Start logging, then drive at 0.5 turn/s (stepper) until the torque passes 1.0 N·m
   (`torque_stop_nm`), or stop by hand at the same torque. The stop must be at least 3× the
   running torque, or the seat cannot be told from the running; raise it if the thread runs
   stiffer than about 0.3 N·m.
4. Note whether it seated (collar on the boss). Back the leg out fully.

4 legs × 4 start angles × 2 loads = **32 runs**. Avoid 0° itself: a hair either side of the
click is a full turn of difference.

Log `t_s`, `angle_deg` (from the run start) and `torque_nm` into `samples.csv` at 50 Hz or more.

## 4. Spin runs (`runs.csv` kind `spin`)

Constant torque from a hanging mass on a string wound on the spool (radius *r*, torque *m g r*).

1. Do section 3 first and read the median running torque τ_run from the first fit report (or
   from the curves). Pick three masses for about 1.5×, 2× and 3× τ_run.
2. Leg at 135° start, 5 N axial load. Wind the string so the falling mass tightens the leg.
3. Release, film the dial (or log the stepper encoder with the motor unpowered) until the leg
   seats or stops.
4. `extra_inertia_kgm2` = spool inertia + *m r²* (r = 0.04 m, *m* = 0.25 kg → 4e-4).

Check the pulley once: with the leg lifted out of the socket, the mass should accelerate the
spool at τ / I; if it is much slower, the pulley friction is too high.

4 legs × 3 torques = **12 runs**.

## 5. Files

Copy `real2sim/templates/` to `real2sim/data/<YYYY-MM-DD>/`, replace the example rows, fill
`session.json` (instruments, temperature: polypropylene friction changes with temperature).
`python -m real2sim.fit real2sim/data/<date>` checks the files before fitting.

## Sources

- FUSE: https://flexion.ai/news/fuse-a-new-post-training-paradigm-for-robot-learning
- Mitutoyo 500-196-30 listings: https://www.hisco.com/Product/500-196-30-65737, https://uk.rs-online.com/web/p/calipers/2455676
- ATO reaction torque sensor (2–200 N·m, $134.92 listed): https://www.ato.com/reaction-torque-sensor-flange-to-square-drive-2-to-200-nm
- HX711 load-cell ADC: https://www.adafruit.com/product/5974, https://sparkfun.com/products/13879
- Imada DIS-RL digital torque screwdriver (0.5 / 2 / 10 N·m, ±0.5 % FS, USB): https://www.checkline.com/product/DIS-RL
- FUTEK TFF325 (12 in-lb ≈ 1.36 N·m): https://www.futek.com/store/torque-sensors/reaction-torque-sensor/oem-flange-to-flange-reaction-TFF325/FSH04057
