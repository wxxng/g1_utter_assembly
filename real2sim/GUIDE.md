# real2sim: calibrating the UTTER thread against a real table (W4)

The thread model in this repository (convex thread pieces, `g1_utter/thread_convex.py`) uses
dimensions estimated from the IKEA assembly instructions and a contact friction, clearance and
stiffness picked in simulation. Nothing has been measured on a real UTTER yet. This folder holds
the measurement protocol, the data format, and the fit that brings the simulated thread to the
measurements, following the loop in Flexion's FUSE: run the **same start condition** on the
real table and in simulation, compare condition by condition, and shrink the gap one round at a
time.

| file | what |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | measurement procedure, bench, tools and prices |
| [`templates/`](templates) | `session.json`, `dimensions.csv`, `runs.csv`, `samples.csv` to copy into `data/<date>/` |
| [`schema.py`](schema.py) | CSV columns, loaders and checks; calipers → `utter_params.json` keys |
| [`rig.py`](rig.py) | the sim bench: one leg, one socket, driven like the real bench |
| [`features.py`](features.py) | features computed the same way from real and sim runs |
| [`fit.py`](fit.py) | grid search over the thread parameters, outputs a candidate and randomization ranges |
| [`report.py`](report.py), [`REPORT_TEMPLATE.md`](REPORT_TEMPLATE.md) | round report: sim prediction vs measurement |
| [`synth.py`](synth.py) | synthetic session from known parameters (tests the fit) |
| [`grid.json`](grid.json) | default search grid and loss weights |
| `rounds.csv` | one line per calibration round (created by the first fit) |

## The loop

1. **Measure** (PROTOCOL.md): calipers and scale on all four legs and sockets; torque-angle
   runs at four start angles and two axial loads per leg; constant-torque spin runs.
   Put the files in `real2sim/data/<YYYY-MM-DD>/`.
2. **Fit**: `python -m real2sim.fit real2sim/data/<date> --jobs 8`. Geometry comes from the
   calipers; the grid search fits thread contact friction, radial clearance, contact `solref`
   and an extra Coulomb drag on the turn (`frictionloss`).
3. **Check**: read `real2sim/out/<date>/report.md` (per-condition seated rate real vs sim, curve
   and turns errors, fitted values, ranges). Re-run gates G1–G5 with the candidate before
   adopting it (W3 runner).
4. **Adopt**: a PR that applies `candidate_params.json` and links the report. The round is one
   line in `rounds.csv`.
5. **Randomize**: `randomization.json` gives each parameter's range for training and for the
   W5 variant sampler: best ± 2 × the spread of the grid points whose loss is within 10 % of the
   best (the error left after the fit, doubled).
6. **Next round**: measure more where the gap is largest (start angles, loads, a robot hand
   instead of the bench), then fit again.

## How the sim replays a real run

`rig.py` builds one socket (ring of 16 boxes for the bore wall, floor, female ridge pieces) and
one leg (core, collar, male ridge pieces) from the same `thread_convex` piece shapes, lead
wedges and contact bits as the full model, at dt 1 ms. It does not modify `g1_utter/`: it swaps
that module's parameters while building. At the repository's parameters it makes 77 male and
85 female pieces, as the full model does (tested).

- The top is upside down and fixed, so gravity pulls the leg into the socket, as on the bench.
- A **driver** on the socket axis turns the leg by its foot. The leg hangs from it with a free
  axial slide and weak lateral and tilt springs, so the thread itself centres the leg.
- **torque-angle**: the driver turns at the run's speed (ramped up over 0.3 s) and stops when
  the torque passes the run's `torque_stop_nm`. The logged torque is the drive-line torque, what
  a reaction sensor under the top or a torque driver reads.
- **spin**: a constant torque on the driver, plus the run's spool + hanging mass inertia.
- **Start angle**: 0° is the "click", found as on the real table: rest the leg on the mouth,
  turn it back slowly, and note where it drops. A start angle *s* turns the leg *s* degrees
  further back before driving. 0° itself is a discontinuity (a hair either way gives a full
  turn more or less), so the protocol uses 45°, 135°, 225° and 315°.

## Loss

Per run, averaged over runs (weights and scales in `grid.json`):

- torque-angle: RMSE between the real and sim torque curves, binned every 15° of *angle still
  to go before the seat* (so an unknown phase between the click and the thread start cannot
  shift the curves), divided by the median real running torque; plus the turns-to-seat error
  / 0.25 turn; plus 1 if one seated and the other did not.
- spin: RMSE of turns(t) / 0.5 turn; plus the seat-time error / 0.5 s; plus the seated mismatch.
- a weak prior pulling `radial_clear` toward the caliper value (bore − core diameter) / 2.

The seat is found from the torque signal alone (it rises above max(4 × running, running +
0.08 N·m) and stays there), the same way for real and sim, so no depth sensor is needed.

## Outputs of `fit.py`

| file | content |
|---|---|
| `fit.json` | every grid point with its loss and loss terms |
| `candidate_params.json` | `utter_params.json` keys from the calipers; convex-mode thread parameters; helical-mode `frictionloss` |
| `randomization.json` | per-parameter best, spread, range (2× rule), and the residual errors |
| `pairs.csv` | each real run next to its sim run |
| `report.md` | the round report |

Two candidate values have no place in the current code yet: `add_convex_threads` has no
argument for the thread contact friction (fixed at 0.3) and the convex mode has no hinge that
could take a `frictionloss`. Applying them needs an `up/` PR to `g1_utter/thread_convex.py`.
For the helical mode the follower hinge `frictionloss` is set from the measured running torque
directly (that mode has no other source of thread resistance).

## Checks (CPU)

```bash
pip install -r requirements.txt -c constraints-cpu.txt pytest   # mujoco 3.12 (3.17+ breaks g1_utter/robot.py)
python -m pytest real2sim/tests -q                               # ~1 min on 4 cores
```

`test_fit_recovers_known_parameters` writes a synthetic session from known values of all four
parameters (with torque, angle, caliper and scale noise) and requires the grid search to return
exactly those values.

Cost: one sim run takes about 1 s of CPU. A full session (11 distinct conditions) on the
default grid (540 points) is about 2 CPU-hours, so 15 min with `--jobs 8`. Results are cached
per grid point in `out/<session>/cache/`, so a re-run with an extended grid only simulates the
new points. No GPU is needed.
