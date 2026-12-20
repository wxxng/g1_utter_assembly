"""Fast CPU checks of the Newton side that need no stepping.

  python tests/newton/test_newton_cpu.py
1. Continuous thread meshes (A/B backends) are closed, have the right topology and volume, and no grid steps.
2. A replicated (multi-world) model keeps the authored MuJoCo contact masks: thread pieces 8/8, stub and
   bore wall 9/9, the rest 1/1 (newton 1.6.1 replicate() splits the mask domain; make_solver unifies it).
3. Piece counts match g1_utter/thread_convex.py; a used-only world (G1) threads one leg and one socket.
4. The G1 hand drive (screw.HAND) turns a leg at about 1 rev/s on MJWarp (CPU device, 2 worlds, 0.3 s).
"""
import collections, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import mujoco                                                               # noqa: E402
import numpy as np                                                          # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.utter import ensure_mujoco_attributes, load_params, mj_attrs, shape_cfg   # noqa: E402
from fad_sim.thread.convex import THREAD_BIT, build_utter_convex, make_solver, profile        # noqa: E402
from fad_sim.thread.sdf_mesh import female_thread_mesh, male_thread_mesh, mesh_check          # noqa: E402

fails = []
p = load_params(); pr = profile(p)

V, F = male_thread_mesh(p, pr)
vol, chi, closed = mesh_check(V, F)
core, crest = math.pi * pr["m_root"] ** 2 * p["stub_len"], math.pi * pr["m_crest"] ** 2 * p["stub_len"]
print(f"male thread mesh: {len(V)} verts, volume {vol * 1e6:.3f} cm3 (core {core * 1e6:.3f}, crest {crest * 1e6:.3f}), chi {chi}, closed {closed}")
if not (closed and chi == 2 and core < vol < crest):
    fails.append("male thread mesh")
V, F = female_thread_mesh(p, pr)
vol, chi, closed = mesh_check(V, F)
lo = math.pi * (p["boss_r"] ** 2 - pr["f_root"] ** 2) * p["sock_depth"]
hi = math.pi * (p["boss_r"] ** 2 - pr["f_crest"] ** 2) * p["sock_depth"]
print(f"female thread mesh: {len(V)} verts, volume {vol * 1e6:.3f} cm3 ({lo * 1e6:.3f}..{hi * 1e6:.3f}), chi {chi} (torus 0), closed {closed}")
if not (closed and chi == 0 and lo < vol < hi):
    fails.append("female thread mesh")
for name, mesh, radii in (("male", male_thread_mesh, (pr["m_root"], pr["m_crest"])),
                          ("female", female_thread_mesh, (pr["f_root"], pr["f_crest"], p["boss_r"]))):
    r = np.linalg.norm(mesh(p, pr)[0][:, :2], axis=1); r = r[r > 1e-6]      # without the cap centres
    off = np.abs(r[:, None] - np.array(radii)).min(axis=1).max()
    print(f"{name} thread mesh: vertices off the root/crest radii by at most {off * 1e6:.2f} um")
    if off > 1e-6:
        fails.append(f"{name} thread mesh has steps on the flanks")

tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
tb, h, info = build_utter_convex(tb, ground=False)
if set(info["pieces"].values()) != {77, 85}:
    fails.append(f"piece counts {info['pieces']}")
main = newton.ModelBuilder(); ensure_mujoco_attributes(main)
main.add_shape_plane(body=-1, width=3.0, length=3.0, cfg=shape_cfg(main), label="floor", custom_attributes=mj_attrs())
main.replicate(tb, world_count=2)
model = main.finalize(device="cpu")
mm = make_solver(model).mj_model                       # MJWarp on the CPU device; builds, does not step
classes = collections.Counter()
for g in range(mm.ngeom):
    name = mm.geom(g).name
    kind = "thread" if "_thr" in name else "stub/bore" if ("_stub" in name or name.startswith("bore")) else "other"
    classes[(kind, int(mm.geom_contype[g]), int(mm.geom_conaffinity[g]))] += 1
print("masks (kind, contype, conaffinity): count", dict(classes))
want = {("thread", THREAD_BIT, THREAD_BIT), ("stub/bore", 1 | THREAD_BIT, 1 | THREAD_BIT), ("other", 1, 1)}
if set(classes) != want:
    fails.append(f"masks {sorted(classes)}")
tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
tb, h, info = build_utter_convex(tb, ground=False, legs=(1,), sockets=(0,))
print("used-only pieces", info["pieces"])
if info["pieces"] != {"leg1": 77, "socket0": 85}:
    fails.append(f"used-only piece counts {info['pieces']}")

from fad_sim.thread.screw import build_batch, run_screw                     # noqa: E402
b = build_batch([(0, 1)] * 2, [0.0, math.radians(30.0)], device="cpu", used_only=True)
r = run_screw(b, 0.3, ctrl="hand", verbose=False, log_every=0.05)
turns, depth = r["turns"][-1], r["depth"][:, :]
print(f"hand drive 0.3 s: turns {np.round(turns, 3).tolist()}  depth_mm {np.round(1000 * depth[-1], 2).tolist()}  nan {r['nan']}")
if r["nan"] or not np.all((turns > 0.2) & (turns < 0.45)) or not np.all(depth[-1] > depth[0]):
    fails.append("hand drive")
for f in fails:
    print("FAIL", f)
print("pass", not fails)
sys.stdout.flush(); os._exit(0 if not fails else 1)
