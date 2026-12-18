# real2sim round <N>: <session folder>

`python -m real2sim.fit` writes this report as `real2sim/out/<session>/report.md`. This
template shows its layout and the part filled in by hand.

> Header: date, number of runs, distinct sim conditions, grid points, reference running torque.

## Fitted parameters

| parameter | before (repo) | fitted | spread (near-optimal) | randomization range (2×) | at grid edge |
|---|---|---|---|---|---|
| thread_friction | 0.3 | | | | |
| radial_clear | 0.0003 m | | | | |
| solref_tc | 0.0015 s | | | | |
| frictionloss | 0 N·m | | | | |

"At grid edge = yes" means the grid should be extended and the fit re-run.

## Geometry from calipers

| key | repo | measured | diff |
|---|---|---|---|

## Sim prediction vs measurement, per condition (FUSE-style)

| kind | start (deg) | axial load (N) | speed / torque | runs | real seated | sim seated | gap (pp) |
|---|---|---|---|---|---|---|---|

Mean per-condition gap: this is the number to drive down round by round (FUSE: 12 pp → 5 pp in
one round on tube insertion).

## Per run

| run | kind | real turns to seat | sim | real running (N·m) | sim | curve RMSE | spin RMSE | sim max pen |
|---|---|---|---|---|---|---|---|---|

## Residual error after the fit

Torque curve RMSE, turns-to-seat error, spin turns(t) RMSE.

## Randomization rule

For each parameter: best ± 2 × spread, where spread is the largest distance from the best value
among grid points whose loss is within 10 % of the best (floored at half a grid step), clipped
at 0 (not at the grid bounds: a range past the grid edge means the grid should grow). Written to `randomization.json` for training and for the W5 sampler.

## Decisions (by hand)

- Adopt the candidate? Gates G1–G5 re-run with it: results file, pass / fail.
- Gap left and its likely cause (bench vs robot hand, temperature, wear after N runs).
- What to measure next round.
