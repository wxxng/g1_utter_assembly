# fad_sim/bench: gates, measurements, chained evaluation (W3)

Numeric checks for the simulation, in the spirit of HolidayFactory's executable checks and its reset-free
24/7-Bench. Everything runs on one backend interface (`backend.py`): MuJoCo CPU (reference, CI), MuJoCo
Warp (GPU, today's `g1_utter/` path) and later Newton (W1 fills in `NewtonBackend`). `g1_utter/` is only
imported.

| File | What it measures |
|---|---|
| `checks.py` | G4: deepest thread-contact penetration after every physics step during batched seating, p99, contact-buffer overflow steps, NaN worlds. G5: zero action for 2 s from a reset state (`initial` scene start, `seated` four legs screwed in and restarted at rest); largest body drift |
| `throughput.py` | physics steps/s, GPU memory, contacts per world and overflow vs. world count, under the seating load (controller as a Warp kernel, 5 steps per CUDA graph) |
| `spin.py` | spin test: leg started by hand, then a driver-limited constant torque (0.05/0.1/0.2 N m); advance per turn / pitch, turns/s, seated / jammed; grid over thread friction, solref and radial clearance |
| `chain.py` | four legs in a row without reset: a mocap hand carries each leg from the floor to its socket, then torque + push screws it in. completed / failed (with reason) / unfinished / undone, chain success vs. per-leg success^4, time, screw work |
| `run.py` | runs the items from `bench/gates.yaml`, judges the gates, writes JSON + Markdown (and `code_commit.txt`, `code.diff` with `--run-dir`) |
| `selftest.py` | checks of the measurement code (a box 1 mm into the floor reads -1 mm, per-world model fields, geometry) |

```bash
python -m fad_sim.bench.selftest                                           # CPU CI
python -m fad_sim.bench.run --backend cpu --preset smoke --out bench/results/ci_bench_smoke.json
# GPU, inside a Slurm job (gpu-dispatch), from a committed commit:
python -m fad_sim.bench.run --backend mjwarp --device cuda:0 --preset full --run-dir runs/w3/<run>
```

Smoke numbers are few-world, short runs that only show the code works; gate values come from `--preset full`.

Notes
- Contact statistics are reduced after every physics step on the device (MJWarp: inside the graph), not sampled at control steps.
- MJWarp generates one contact for cylinder pairs (MULTICCD warning), so it reports fewer contacts per world than MuJoCo CPU; penetration agrees within 0.01 mm on the 0.5 s seating check (2 worlds).
- The G1 scene (`--scene` in `throughput.py`) needs the G1 + Sharpa meshes (`G1_SHARPA_DIR`) and is not run in CI.
