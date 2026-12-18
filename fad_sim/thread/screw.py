"""Batched screw-in on Newton: one UTTER per world, one leg screwed into one socket by torque + push.

This is the Newton side of tests/test_convex_thread.py (G1, G2) with the same controller:
push 2 N along the socket axis, torque tau = clip(0.12 + 0.004 * (2 pi - spin), -0.3, 0.3) N m about it,
tau updated every 5 physics steps, dt 1 ms. A leg starts 1.5 mm outside the socket mouth, coaxial,
turned by `yaw` about the axis. It counts as seated when its tip is within 1.5 mm of the seat depth
(stub_len), the criterion of tests/test_convex_thread.py.

Worlds are independent: world w screws leg j into socket k at start yaw `yaw`, given as lists.
Collision backends (for the A/B of the plan):
  mujoco        : MuJoCo / MJWarp contacts on the convex pieces (main path, use_mujoco_contacts=True)
  newton        : Newton's collision pipeline on the same convex pieces (use_mujoco_contacts=False)
  newton_sdf    : Newton pipeline, continuous thread meshes with SDF collision (fad_sim.thread.sdf_mesh)
  newton_hydro  : as newton_sdf, hydroelastic contacts
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import warp as wp

import newton

from ..assets.utter import ensure_mujoco_attributes, mj_attrs, shape_cfg
from .convex import DT, SOLVER_KW, build_utter_convex, make_solver

PUSH_N = 2.0
SUB = 5                         # physics steps per controller update (and per CUDA graph launch)
SEAT_TOL = 0.0015


@wp.kernel
def screw_ctrl_kernel(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                      leg_body: wp.array[wp.int32], top_body: wp.array[wp.int32],
                      sock_local: wp.array[wp.transform], tip_local: wp.vec3, push: float, on: wp.array[wp.int32],
                      update: int, dt: float,
                      tau: wp.array[float], ang: wp.array[float], depth: wp.array[float], spin_out: wp.array[float],
                      body_f: wp.array[wp.spatial_vector]):
    w = wp.tid()
    lb = leg_body[w]
    sock = body_q[top_body[w]] * sock_local[w]
    zs = wp.quat_rotate(wp.transform_get_rotation(sock), wp.vec3(0.0, 0.0, 1.0))
    om = wp.spatial_bottom(body_qd[lb])
    spin = wp.dot(om, zs)
    if update != 0:
        tau[w] = wp.clamp(0.12 + 0.004 * (2.0 * wp.pi - spin), -0.3, 0.3)
    tip = wp.transform_point(body_q[lb], tip_local)
    depth[w] = wp.dot(tip - wp.transform_get_translation(sock), zs)
    spin_out[w] = spin
    ang[w] = ang[w] + spin * dt
    if on[w] != 0:
        body_f[lb] = wp.spatial_vector(push * zs, tau[w] * zs)
    else:
        body_f[lb] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))


@dataclass
class Batch:
    model: newton.Model
    solver: object
    pipeline: object
    contacts: object
    state_0: newton.State
    state_1: newton.State
    control: newton.Control
    leg_body: wp.array
    top_body: wp.array
    sock_local: wp.array
    tip_local: wp.vec3
    params: dict
    nworld: int


def socket_local_xforms(p):
    bx, by = p["boss_xy"]
    return [wp.transform(wp.vec3(sx * bx, sy * by, -p["boss_h"]), wp.quat_identity())
            for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]]


def build_batch(pairs, yaws, *, device=None, backend="mujoco", solver_kw=None, template_fn=None, cpu_solver=False):
    """pairs[w] = (socket k, leg j); yaws[w] = leg start yaw about the socket axis [rad]."""
    n = len(pairs)
    tb = newton.ModelBuilder()
    ensure_mujoco_attributes(tb)
    if template_fn is None and backend in ("newton_sdf", "newton_hydro"):
        from .sdf_mesh import build_utter_sdf
        h = build_utter_sdf(tb, hydroelastic=backend == "newton_hydro")
    elif template_fn is None:
        tb, h, _ = build_utter_convex(tb, ground=False)
    else:
        h = template_fn(tb, backend)
    p = h.params
    nb_world = tb.body_count
    main = newton.ModelBuilder()
    ensure_mujoco_attributes(main)
    main.add_shape_plane(body=-1, width=3.0, length=3.0, cfg=shape_cfg(main), label="floor",
                         custom_attributes=mj_attrs())
    main.replicate(tb, world_count=n)
    model = main.finalize(device=device)

    # start poses: leg j coaxial with socket k, 1.5 mm outside the mouth, turned by yaw
    sl = socket_local_xforms(p)
    body_q = model.body_q.numpy()           # finalize() leaves the authored poses here
    jq = model.joint_q.numpy()
    jqs = model.joint_q_start.numpy()
    jchild = model.joint_child.numpy()
    leg_idx, top_idx, sock_tf = [], [], []
    for w, ((k, j), yaw) in enumerate(zip(pairs, yaws)):
        top = w * nb_world + h.top
        leg = w * nb_world + h.legs[j]
        X_top = wp.transform(*body_q[top][:3], *body_q[top][3:])
        X_s = X_top * sl[k]
        X_leg = X_s * wp.transform(wp.vec3(0.0, 0.0, -0.0015 - (p["leg_len"] + p["collar_t"] + p["stub_len"])),
                                   wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)))
        jnt = int(np.flatnonzero(jchild == leg)[0])
        jq[jqs[jnt]:jqs[jnt] + 7] = [*X_leg.p, *X_leg.q]
        leg_idx.append(leg); top_idx.append(top); sock_tf.append(sl[k])
    model.joint_q.assign(jq)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    control = model.control()

    kw = dict(solver_kw or {})
    pipeline = contacts = None
    if backend == "mujoco":
        solver = make_solver(model, cpu=cpu_solver, **kw)
    else:
        pipeline = newton.CollisionPipeline(model, reduce_contacts=True, rigid_contact_max=kw.pop("rigid_contact_max", 2048 * n),
                                            broad_phase="sap")
        contacts = pipeline.contacts()
        solver = make_solver(model, cpu=cpu_solver, use_mujoco_contacts=False, **kw)
    dev = model.device
    return Batch(model, solver, pipeline, contacts, state_0, state_1, control,
                 wp.array(leg_idx, dtype=wp.int32, device=dev), wp.array(top_idx, dtype=wp.int32, device=dev),
                 wp.array(sock_tf, dtype=wp.transform, device=dev),
                 wp.vec3(0.0, 0.0, p["leg_len"] + p["collar_t"] + p["stub_len"]), p, n)


def run_screw(b: Batch, seconds: float, *, push=PUSH_N, on=None, log_every=0.1, use_graph=None, verbose=True):
    """Step all worlds; returns dict of arrays: t, depth[T, N], turns[T, N] (logged every log_every s)."""
    dev = b.model.device
    n = b.nworld
    tau = wp.zeros(n, dtype=float, device=dev)
    ang = wp.zeros(n, dtype=float, device=dev)
    depth = wp.zeros(n, dtype=float, device=dev)
    spin = wp.zeros(n, dtype=float, device=dev)
    on_arr = wp.array(np.ones(n, np.int32) if on is None else np.asarray(on, np.int32), dtype=wp.int32, device=dev)
    use_graph = (wp.get_device(dev).is_cuda if use_graph is None else use_graph)
    nan_seen = False

    def substeps():
        for i in range(SUB):
            wp.launch(screw_ctrl_kernel, dim=n, device=dev,
                      inputs=[b.state_0.body_q, b.state_0.body_qd, b.leg_body, b.top_body, b.sock_local, b.tip_local,
                              push, on_arr, 1 if i == 0 else 0, DT],
                      outputs=[tau, ang, depth, spin, b.state_0.body_f])
            if b.pipeline is not None:
                b.pipeline.collide(b.state_0, b.contacts)
            b.solver.step(b.state_0, b.state_1, b.control, b.contacts, DT)
            b.state_0, b.state_1 = b.state_1, b.state_0

    graph = None
    if use_graph:
        substeps()                                   # warm up (module loads) outside the capture
        with wp.ScopedCapture(device=dev) as cap:    # SUB is odd: capture two launches so states line up
            substeps(); substeps()
        graph = cap.graph
    steps = int(round(seconds / DT))
    every = max(1, int(round(log_every / DT)))
    T, D, A = [], [], []
    t0 = time.time()
    done = SUB * (3 if graph is not None else 0)
    next_log = every
    while done < steps:
        if graph is not None:
            wp.capture_launch(graph); done += 2 * SUB
        else:
            substeps(); done += SUB
        if done >= next_log:
            next_log += every
            d = depth.numpy()
            nan_seen |= not np.all(np.isfinite(d))
            T.append(done * DT); D.append(d.copy()); A.append(ang.numpy() / (2 * math.pi))
            if verbose and len(T) % max(1, int(round(1.0 / log_every))) == 0:
                wall = time.time() - t0
                print(f"t {done * DT:5.2f} depth_mm(w0..3) {np.round(1000 * d[:4], 2).tolist()} seated "
                      f"{np.mean(d > b.params['stub_len'] - SEAT_TOL):.3f}  {done * n / max(wall, 1e-9):.0f} steps/s",
                      flush=True)
    wp.synchronize_device(dev)
    if not T or T[-1] < done * DT:                   # always end with the final state
        d = depth.numpy()
        nan_seen |= not np.all(np.isfinite(d))
        T.append(done * DT); D.append(d.copy()); A.append(ang.numpy() / (2 * math.pi))
    wall = time.time() - t0
    return dict(t=np.array(T), depth=np.array(D), turns=np.array(A), wall_s=wall,
                steps_per_s=steps * n / max(wall, 1e-9), nan=bool(nan_seen))


def seated(res, p, by_time=None):
    """Fraction-ready boolean per world: seated at the end (or at by_time) and still seated at the end."""
    d = res["depth"]
    seat = d > p["stub_len"] - SEAT_TOL
    if by_time is None:
        return seat[-1]
    i = int(np.searchsorted(res["t"], by_time - 1e-9))
    i = min(i, len(res["t"]) - 1)
    return seat[i] & seat[-1]
