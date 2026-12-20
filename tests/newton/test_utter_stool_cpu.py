"""UTTER stool on the Newton side (CPU): the UTTER table builder and threads with the stool params.

  python tests/newton/test_utter_stool_cpu.py [--backend helical|mujoco] [--flip] [--log bench/results/ci_utter_stool.json]

1. Geometry: four sockets at the seat corners, legs that stand the stool at H (27 cm), the same thread piece counts
   as the table (the thread is the same, estimated from the assembly PDFs).
2. Screw: the G1 hand drive (fad_sim.thread.screw.HAND) seats a leg in two sockets (two start yaws) within 8 s.
   --backend helical (default, CI: about 8 s wall per simulated s on one CPU world) or mujoco (convex thread pieces,
   about 50 s wall per simulated s per world on the CPU; one world per socket, so about 15 min).
3. --flip: all four legs screwed in (convex), the stool lifted, flipped, set on its legs and lifted again
   (fad_sim.thread.flip, gate G3 bounds: depth loss <= 1 mm, unscrew < 10 deg). Hours on the CPU: run it on a GPU.
"""
import argparse, json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np                                                          # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.utter import ensure_mujoco_attributes, load_product, socket_xy   # noqa: E402
from fad_sim.thread.convex import build_utter_convex                        # noqa: E402
from fad_sim.thread.screw import build_batch, run_screw, seated             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--flip", action="store_true")
ap.add_argument("--backend", default="helical", choices=["helical", "mujoco"])
ap.add_argument("--device", default="cpu")
ap.add_argument("--seconds", type=float, default=8.0)
ap.add_argument("--log", default=None)
a = ap.parse_args()

fails, out = [], {}
p = load_product("utter_stool")

# 1. geometry
tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
tb, h, info = build_utter_convex(tb, params=p, ground=False)
xy = np.array(socket_xy(p))
stand_h = p["leg_len"] + p["boss_h"]
out["geometry"] = dict(sockets_xy_m=xy.tolist(), legs=len(h.legs), stand_height_m=stand_h, pieces=info["pieces"],
                       bodies=tb.body_count, shapes=tb.shape_count)
print("geometry", out["geometry"])
if len(h.legs) != 4 or not np.allclose(np.abs(xy), p["boss_xy"]):
    fails.append("socket layout")
if abs(stand_h - 0.27) > 1e-9:
    fails.append(f"stand height {stand_h}")
if set(info["pieces"].values()) != {77, 85}:
    fails.append(f"piece counts {info['pieces']}")
if not (abs(p["boss_xy"][0]) + p["boss_r"] <= p["L"] / 2):
    fails.append("bosses stick out of the seat")

# 2. screw: hand drive, leg 1 into socket 0 and leg 3 into socket 2
pairs = [(0, 1), (2, 3)]
yaws = [0.0, 2.0]
t0 = time.time()
b = build_batch(pairs, yaws, device=a.device, params=p, backend=a.backend)
res = run_screw(b, a.seconds, ctrl="hand", log_every=0.5, verbose=False)
ok = seated(res, p)
out["screw"] = dict(backend=a.backend, pairs=pairs, yaws_rad=yaws, seconds=a.seconds, final_depth_mm=np.round(1000 * res["depth"][-1], 3).tolist(),
                    turns=np.round(res["turns"][-1], 3).tolist(), seated=ok.tolist(), nan=res["nan"],
                    seat_mm=1000 * p["stub_len"], wall_s=round(time.time() - t0, 1))
print("screw", out["screw"])
if not ok.all() or res["nan"]:
    fails.append("screw: not all seated")

# 3. flip
if a.flip:
    from fad_sim.thread.flip import run_flip
    r = run_flip(nworld=2, device=a.device, verbose=False, params=p)
    out["flip"] = {k: r[k] for k in ("nworld", "seat_mm", "max_depth_loss_mm", "max_unscrew_deg", "stand_ok_fraction",
                                     "seated_after_screw_fraction", "finite")}
    print("flip", out["flip"])
    if not (r["finite"] and r["seated_after_screw_fraction"] == 1.0 and r["max_depth_loss_mm"] <= 1.0
            and r["max_unscrew_deg"] < 10.0 and r["stand_ok_fraction"] == 1.0):
        fails.append("flip")

out["pass"] = not fails
out["fails"] = fails
if a.log:
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    with open(a.log, "w") as f:
        json.dump(out, f, indent=1)
print("pass", not fails, fails)
sys.exit(1 if fails else 0)
