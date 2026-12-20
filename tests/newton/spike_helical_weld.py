"""Spike: can the helical coupling run on Newton (SolverMuJoCo + MJWarp) with per-world weld toggles?

The helical mode of g1_utter (helical_batch.py) needs, per world and at run time:
  1. switch a weld catch{k}_{j} on and off           (eq_active[world, eq])
  2. write that weld's relpose for this world only   (eq_data[world, eq], 11 floats)
  3. switch the slide-hinge thread coupling on/off   (joint equality, polycoef pitch / 2 pi)
and it must work inside a captured CUDA graph (writes happen between launches).

This builds a minimal 2-world model with the same structure as one socket of utter.xml (static base,
slide body, hinge body = follower, free leg; a weld follower-leg and a slide = pitch/2pi * hinge mimic)
and checks each item through two routes:
  A. Newton attributes: model.mujoco.equality_constraint_{enabled,relpose}, model.constraint_mimic_enabled,
     then solver.notify_model_changed(ModelFlags.CONSTRAINT_PROPERTIES)
  B. direct writes into solver.mjw_data.eq_active / solver.mjw_model.eq_data (what helical_batch.py does)

  python tests/newton/spike_helical_weld.py [--device cuda:0] [--log bench/results/spike_helical.json]
Runs on CPU too (MJWarp kernels on the CPU device; slow first compile).
"""
import argparse, json, math, os, sys, time

import numpy as np
import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import newton                                                               # noqa: E402
from newton._src.solvers.mujoco.equality import _add_equality_constraint    # noqa: E402  (no public API in 1.6.1)

ap = argparse.ArgumentParser()
ap.add_argument("--device", default=None)
ap.add_argument("--log", default="")
ap.add_argument("--graph", type=int, default=-1, help="1: run phases as a captured CUDA graph (default: on CUDA)")
a = ap.parse_args()
dev = wp.get_device(a.device)
use_graph = dev.is_cuda if a.graph < 0 else bool(a.graph)
PITCH = 0.0045
K = PITCH / (2 * math.pi)
DT = 0.001

tb = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
newton.solvers.SolverMuJoCo.register_custom_attributes(tb)
I = wp.mat33(*np.diag([2e-5] * 3).flatten())
base = tb.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), mass=0.0, label="base")
j_base = tb.add_joint_fixed(-1, base, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), label="base_fix")
slide = tb.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), mass=0.01, inertia=I, label="slide")
j_slide = tb.add_joint_prismatic(base, slide, axis=(0.0, 0.0, 1.0), limit_lower=0.0, limit_upper=0.02, label="sock_slide")
fol = tb.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()), mass=0.01, inertia=I, label="follower")
j_hinge = tb.add_joint_revolute(slide, fol, axis=(0.0, 0.0, 1.0), label="sock_hinge")
tb.add_articulation([j_base, j_slide, j_hinge], label="socket")
for jj in (j_slide, j_hinge):                                   # utter.xml: damping 0.5 / 0.002
    d0 = tb.joint_qd_start[jj]
    tb.joint_target_kd[d0] = 0.0
leg = tb.add_body(xform=wp.transform(wp.vec3(0.3, 0.0, 0.5), wp.quat_identity()), mass=0.15,
                  inertia=wp.mat33(*np.diag([0.0018, 0.0018, 0.00003]).flatten()), label="leg")
weld = _add_equality_constraint(tb, newton.solvers.SolverMuJoCo.EqType.WELD, body1=fol, body2=leg, enabled=False, label="catch")
mimic = tb.add_constraint_mimic(j_slide, j_hinge, coef0=0.0, coef1=K, enabled=False, label="thread")

main = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
newton.solvers.SolverMuJoCo.register_custom_attributes(main)
main.replicate(tb, world_count=2)
model = main.finalize(device=dev)
solver = newton.solvers.SolverMuJoCo(model, separate_worlds=True, integrator="implicitfast", cone="elliptic", impratio=10.0)
# stiff thread coupling, as utter.xml's thread{k} (its solref -1e7 -6000 is in stiffness form); the default
# 0.02 s lets the slide lag a fast-turning hinge. eq_solref has a world dimension in MJWarp.
mjm = solver.mj_model
mim = [i for i in range(mjm.neq) if mjm.eq_type[i] == 2]          # mjEQ_JOINT
esr = solver.mjw_model.eq_solref.numpy(); esr[:, mim] = [0.002, 1.0]; solver.mjw_model.eq_solref.assign(esr)
s0, s1, ctrl = model.state(), model.state(), model.control()
newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
nb = tb.body_count
res = dict(device=str(dev), newton=newton.__version__, mujoco_warp=__import__("mujoco_warp").__version__ if hasattr(__import__("mujoco_warp"), "__version__") else "?",
           neq_mujoco=int(solver.mj_model.neq), eq_types=[int(t) for t in solver.mj_model.eq_type],
           eq_data_shape=list(solver.mjw_model.eq_data.shape), eq_active_shape=list(solver.mjw_data.eq_active.shape))
print(res, flush=True)


def leg_pose(w):
    q = s0.body_q.numpy()
    return q[w * nb + leg], q[w * nb + fol]


def run(seconds, torque=None, force=None):
    global s0, s1
    f = np.zeros((model.body_count, 6), np.float32)
    if torque is not None:
        for w, t in enumerate(torque):
            f[w * nb + leg, 5] = t
    if force is not None:
        for w, fy in enumerate(force):
            f[w * nb + leg, 1] = fy
    steps = int(seconds / DT)

    def sim(n):
        global s0, s1
        for _ in range(n):
            s0.body_f.assign(f)
            solver.step(s0, s1, ctrl, None, DT)
            s0, s1 = s1, s0
    if use_graph:
        s0.body_f.assign(f)
        with wp.ScopedCapture(device=dev) as cap:
            for _ in range(10):
                solver.step(s0, s1, ctrl, None, DT); s0, s1 = s1, s0
        for _ in range(steps // 10):
            wp.capture_launch(cap.graph)
    else:
        sim(steps)
    wp.synchronize_device(dev)


def rel(w):
    """Leg pose in the follower frame: (position [m], yaw [rad])."""
    l, fo = leg_pose(w)
    Xl = wp.transform(wp.vec3(*l[:3]), wp.quat(*l[3:])); Xf = wp.transform(wp.vec3(*fo[:3]), wp.quat(*fo[3:]))
    r = wp.transform_inverse(Xf) * Xl
    qx, qy, qz, qw = r.q
    return np.array(r.p), 2 * math.atan2(qz, qw)


jadr = {nm: int(mjm.jnt_qposadr[i]) for i in range(mjm.njnt) for nm in ("sock_slide", "sock_hinge")
        if mjm.joint(i).name.startswith(nm)}


def slide_hinge(w):
    """(slide [m], hinge [rad]) of world w, read from MJWarp's qpos (Newton's State has no joint_q here)."""
    q = solver.mjw_data.qpos.numpy()[w]
    return float(q[jadr["sock_slide"]]), float(q[jadr["sock_hinge"]])


checks = {}
ne = model.custom_frequency_counts.get("mujoco:equality_constraint", 0) // 2
nm = model.constraint_mimic_enabled.shape[0] // 2

# ---- route A: Newton attributes -> notify_model_changed
# A1: weld on in world 0 only, relpose = leg 0.10 m along +x of the follower, yaw 0
en = model.mujoco.equality_constraint_enabled.numpy(); en[0 * ne + 0] = True; en[1 * ne + 0] = False
model.mujoco.equality_constraint_enabled.assign(en)
rp = model.mujoco.equality_constraint_relpose.numpy()
rp[0 * ne + 0] = [0.10, 0, 0, 0, 0, 0, 1]
model.mujoco.equality_constraint_relpose.assign(rp)
solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
run(0.5)
p0, y0 = rel(0); p1, y1 = rel(1)
print("A1 world0 rel", p0, y0, "| world1 rel", p1, y1, flush=True)
checks["A1_weld_on_world0_only"] = dict(world0_rel=p0.tolist(), world1_rel=p1.tolist(),
                                        ok=bool(abs(np.linalg.norm(p0) - 0.10) < 2e-3 and abs(p1[0] - 0.30) < 1e-3))
# A2: weld on in world 1 with a different relpose (0.05 m, yaw 90 deg); world 0 keeps its own
en[1 * ne + 0] = True; model.mujoco.equality_constraint_enabled.assign(en)
rp[1 * ne + 0] = [0.05, 0, 0, 0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
model.mujoco.equality_constraint_relpose.assign(rp)
solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
run(0.5)
p0b, y0b = rel(0); p1b, y1b = rel(1)
print("A2 world0 rel", p0b, y0b, "| world1 rel", p1b, y1b, flush=True)
checks["A2_relpose_per_world"] = dict(world0_rel=p0b.tolist(), world0_yaw=y0b, world1_rel=p1b.tolist(), world1_yaw=y1b,
                                      ok=bool(np.allclose(p0b, p0, atol=2e-3) and abs(np.linalg.norm(p1b) - 0.05) < 2e-3
                                              and abs(abs(y1b) - math.pi / 2) < 0.05))
# A3: thread coupling (mimic) on in world 0 only, both worlds turned by the same torque on the leg
me = model.constraint_mimic_enabled.numpy(); me[0 * nm + 0] = True; me[1 * nm + 0] = False
model.constraint_mimic_enabled.assign(me)
solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
z00, h00 = slide_hinge(0); z10, h10 = slide_hinge(1)
run(1.0, torque=[0.005, 0.005])
z01, h01 = slide_hinge(0); z11, h11 = slide_hinge(1)
dz0, dz1 = z01 - z00, z11 - z10
dh0, dh1 = h01 - h00, h11 - h10
print(f"A3 world0 dslide {dz0 * 1000:.3f} mm dhinge {dh0:.3f} rad -> {1000 * dz0 / dh0 if dh0 else float('nan'):.4f} mm/rad"
      f" (pitch/2pi = {K * 1000:.4f}) | world1 dslide {dz1 * 1000:.3f} mm dhinge {dh1:.3f} rad", flush=True)
checks["A3_mimic_per_world"] = dict(world0_dslide_mm=1000 * dz0, world0_dhinge_rad=dh0, world1_dslide_mm=1000 * dz1,
                                    world1_dhinge_rad=dh1,
                                    ok=bool(abs(dh0) > 0.5 and abs(dz0 / dh0 - K) < 0.02 * K and abs(dh1) > 0.5 and abs(dz1) < 1e-4))

# ---- route B: direct writes (as g1_utter/helical_batch.py does on MJWarp)
ea = solver.mjw_data.eq_active.numpy()
ed = solver.mjw_model.eq_data.numpy()
mj = solver.mj_model
wi = [i for i in range(mj.neq) if mj.eq_type[i] == 1]           # mjEQ_WELD
print("mj eq types", list(mj.eq_type), "weld rows", wi, flush=True)
iw = wi[0]
ea[1, iw] = False                                                # world 1 weld off by direct write
ed[0, iw, 3:10] = [0.0, 0.08, 0.0, 1.0, 0.0, 0.0, 0.0]           # world 0: relpos (0, 0.08, 0), quat wxyz identity
solver.mjw_data.eq_active.assign(ea); solver.mjw_model.eq_data.assign(ed)
p1c0, _ = rel(1)
run(0.5, force=[0.2, 0.2])                     # pull both legs along +y: a held leg stays, a free one leaves
p0c, _ = rel(0); p1c, _ = rel(1)
print("B world0 rel", p0c, "| world1 rel before", p1c0, "after", p1c, flush=True)
checks["B_direct_writes"] = dict(world0_rel=p0c.tolist(), world1_rel_before=p1c0.tolist(), world1_rel_after=p1c.tolist(),
                                 ok=bool(abs(p0c[1] - 0.08) < 3e-3 and abs(p0c[0]) < 3e-3
                                         and np.linalg.norm(p1c - p1c0) > 0.05))
# does a later notify_model_changed overwrite direct writes? (it should: route A is the source of truth)
solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
ea2 = solver.mjw_data.eq_active.numpy()
checks["B_overwritten_by_notify"] = dict(world1_active_after_notify=bool(ea2[1, iw]), note="True means notify restores Newton's values")
res["checks"] = checks
res["graph"] = use_graph
res["pass"] = all(c.get("ok", True) for c in checks.values())
print(json.dumps(res, indent=1, default=float))
if a.log:
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    json.dump(res, open(a.log, "w"), indent=1, default=float)
