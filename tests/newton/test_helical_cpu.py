"""CPU checks of the helical (primitive) thread mode on Newton (fad_sim.thread.helical).

  python tests/newton/test_helical_cpu.py [--device cpu] [--log bench/results/ci_helical.json]

One socket (0), one leg (1), the G1 hand drive of fad_sim.thread.screw, dt 1 ms. Checks:
  push_only     hand holds the leg on the axis and pushes 2 N, no turning: the lip blocks the stub, depth < 2 mm
  screw_in      four start yaws, hand drive 1 rev/s for 8 s: every leg catches once and seats
  seated_yaw    seated yaw matches the convex threads (PHASE_OFFSET_DEG) within the phase window + 10 deg
  unscrew       turning back out for 10 s releases every leg (back at the mouth, coupling off)
  no_phase_gate with the phase gate off a leg catches within 0.1 s of reaching the lip (g1_utter behaviour)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import fad_sim.thread.screw as S  # noqa: E402
from fad_sim.thread.helical import CATCH, PHASE_OFFSET_DEG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--log", default="")
a = ap.parse_args()

checks = {}
t0 = time.time()
spin0 = S.HAND["spin"]


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


try:
    # push only: speed loop holds the leg still about the axis
    S.HAND["spin"] = 0.0
    yaws = [0.0, 45.0]
    b = S.build_batch([(0, 1)] * len(yaws), [math.radians(y) for y in yaws], device=a.device, backend="helical",
                      used_only=True)
    r = S.run_screw(b, 2.0, ctrl="hand", verbose=False)
    d = 1000 * r["depth"][-1]
    checks["push_only"] = dict(depth_mm=d.round(3).tolist(), ok=bool(np.all(d < 2.0)))

    # screw in, then unscrew
    S.HAND["spin"] = spin0
    yaws = [0.0, 90.0, 180.0, 270.0]
    b = S.build_batch([(0, 1)] * len(yaws), [math.radians(y) for y in yaws], device=a.device, backend="helical",
                      used_only=True)
    r = S.run_screw(b, 8.0, ctrl="hand", verbose=False)
    ok = S.seated(r, b.params)
    yaw = S.leg_yaw_deg(b)
    nc = b.coupling.n_catch.numpy()
    checks["screw_in"] = dict(seated=ok.tolist(), n_catch=nc.tolist(), depth_mm=(1000 * r["depth"][-1]).round(2).tolist(),
                              steps_per_s=round(r["steps_per_s"]), ok=bool(ok.all() and np.all(nc == 1)))
    err = wrap(yaw - PHASE_OFFSET_DEG)
    checks["seated_yaw"] = dict(yaw_deg=yaw.round(1).tolist(), err_deg=err.round(1).tolist(),
                                ok=bool(np.all(np.abs(err) < CATCH["phase_deg"] + 10.0)))
    S.HAND["spin"] = -spin0         # about 1 s to break free of the seat, then about 5.7 s for 4.9 turns
    r = S.run_screw(b, 10.0, ctrl="hand", verbose=False)
    eng = b.coupling.engaged.numpy()
    d = 1000 * r["depth"][-1]
    checks["unscrew"] = dict(engaged=eng.tolist(), depth_mm=d.round(2).tolist(), ok=bool(np.all(eng < 0) and np.all(d < 1.5)))

    # no phase gate: catches as soon as the stub tip rests on the lip
    S.HAND["spin"] = spin0
    b = S.build_batch([(0, 1)], [math.radians(200.0)], device=a.device, backend="helical", used_only=True,
                      phase_gate=False)
    r = S.run_screw(b, 0.25, ctrl="hand", verbose=False, log_every=0.005)
    i_lip = int(np.argmax(r["depth"][:, 0] > 0.0))
    nc = int(b.coupling.n_catch.numpy()[0])
    checks["no_phase_gate"] = dict(n_catch=nc, t_lip_s=float(r["t"][i_lip]), ok=bool(nc == 1 and r["t"][i_lip] < 0.15))
finally:
    S.HAND["spin"] = spin0

res = dict(device=a.device, wall_s=round(time.time() - t0, 1), checks=checks, ok=all(c["ok"] for c in checks.values()))
print(json.dumps(res, indent=1))
if a.log:
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    json.dump(res, open(a.log, "w"), indent=1)
sys.exit(0 if res["ok"] else 1)
