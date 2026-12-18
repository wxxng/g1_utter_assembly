"""Fast CPU checks of the Newton side that need no stepping.

  python tests/newton/test_newton_cpu.py
1. Continuous thread meshes (A/B backends) are closed and have the right topology and volume.
2. A replicated (multi-world) model keeps the authored MuJoCo contact masks: thread pieces 8/8, stub and
   bore wall 9/9, the rest 1/1 (newton 1.6.1 replicate() splits the mask domain; make_solver unifies it).
3. Piece counts match g1_utter/thread_convex.py.
"""
import collections, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import mujoco                                                               # noqa: E402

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
for f in fails:
    print("FAIL", f)
print("pass", not fails)
sys.stdout.flush(); os._exit(0 if not fails else 1)
