# 002. Pin the Newton stack and mujoco

- Date: 2026-12-18
- Status: accepted (proposed by W0, merged with PR 1)

## Findings (PyPI, checked 2026-12-18)

| Package | Latest | Pinned by Isaac Lab 3.0.0 |
|---|---|---|
| isaaclab | 3.0.0 (2026-10-19, Python 3.12 only) | |
| newton | 1.9.0 (mujoco-warp ~4.1) | 1.6.1 (mujoco / mujoco-warp ~3.12) |
| warp-lang | 1.20.1 | 1.17.0 |
| mujoco, mujoco-warp | 4.2.0 | 3.12 (through newton 1.6.1) |
| torch | | 2.11.0 |
| rsl-rl-lib | 6.1.0 | 5.5.1 |

The GitHub tag `v3.0.0` is also the latest stable Isaac Lab release.

`add_pair_welds` in `g1_utter/robot.py` passes 11 values as weld equality `data`. mujoco 3.17 and later require 12 and raise `ValueError: data should be a list/array of size 12`. Code-verified in the W0 container (compile of `utter_only_spec()` + `add_convex_threads`): 3.12, 3.13, 3.15, 3.16 pass; 3.17, 4.0, 4.2 fail. `requirements.txt` says `mujoco>=3.3`, so a fresh install now gets 4.2 and the tests fail at once.

CPU tests on mujoco 3.12.0 (run-verified, W0 container, Python 3.13, base commit 1b58687, 2026-12-18; one run each): `test_convex_thread.py --engine cpu` pass (8 s); `test_flip.py` pass (41 s, min depth 21.39 mm vs. seat 22.0 mm, max unscrew 0.93°).

## Decision

- `requirements-newton.txt` follows what Isaac Lab 3.0.0 pins on PyPI: isaaclab 3.0.0, newton[sim] 1.6.1, warp-lang 1.17.0, mujoco / mujoco-warp 3.12.0, torch 2.11.0, rsl-rl-lib 5.5.1.
- CPU CI installs `requirements.txt -c constraints-cpu.txt`, pinning mujoco 3.12.0, so the MJWarp baselines and the Newton side use the same MuJoCo version.
- Moving to newton 1.9 / mujoco 4.x first needs the weld `data` fix upstream (`up/` PR, after the user's OK). A pin bump is one PR that re-runs every gate.

## Open

- Which mujoco-warp version produced the README numbers (105k physics steps/s etc.) is unknown. When G2 / G6 baselines are re-measured, record the versions in the result JSON.
