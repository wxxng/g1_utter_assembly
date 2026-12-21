"""G3 on Newton: screw four legs into the upside-down top, flip the table with a gripper, stand it, lift it.

Port of tests/test_flip.py to the Newton API, batched over worlds (worlds differ in the legs' start yaw).
The gripper is a kinematic body (a MuJoCo mocap body) welded to the top by an equality that is switched
on and off per phase, and its pose is written into MJWarp's mocap arrays every step.

Phases (s): screw 0-8 (hand drive on each leg until it is within 0.3 mm of the seat), settle to 9.0,
grab 9.0, lift 0.55 m to 10.0, turn 180 deg about x to 12.0, lower onto the feet to 13.4, release 13.5,
stand to 15.5, grab again and lift 0.3 m to 17.0, hold to 19.0. The kernel gets the time since the grab.
Pass (as tests/test_flip.py): after the screw phase every leg stays within 1 mm of the seat and turns
back < 10 deg, and the table stands upright.
"""
from __future__ import annotations

import math
import time

import numpy as np
import warp as wp

import newton

from ..assets.utter import ensure_mujoco_attributes, mj_attrs, shape_cfg, socket_local_xforms
from .convex import DT, build_utter_convex, make_solver
from .penetration import PenetrationMeter, summary
from .screw import HAND, at_seat
from newton._src.solvers.mujoco.equality import _add_equality_constraint   # no public API in newton 1.6.1

# Screw phase: the G1 hand drive on all four legs (1 rev/s, every leg seats within 8 s). The free torque spin of
# tests/test_flip.py left 7 of 256 legs unseated, and those then fail the flip for another reason.
T_SCREW = 8.0
T_REL = T_SCREW + 0.5
# Four fully seated legs give up to 2069 broadphase pairs per world (8e912d9, 16 worlds). Pairs over nconmax are
# dropped: at 1024, 7 of 16 worlds diverged (bc0493e).
NCONMAX, NJMAX = 3072, 6144
T_GRAB = T_REL + 0.5
T_LIFT1, T_TURN, T_DOWN = T_GRAB + 1.0, T_GRAB + 3.0, T_GRAB + 4.5
T_STAND_END = T_DOWN + 2.0
T_LIFT2_END = T_STAND_END + 1.5
T_END = T_LIFT2_END + 2.0


@wp.func
def smooth(x: float):
    y = wp.clamp(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


@wp.kernel
def flip_kernel(t: float, body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector], body_com: wp.array[wp.vec3],
                hand_k: wp.vec4, hand_spin: wp.vec3,
                top_body: wp.array[wp.int32], legs: wp.array2d[wp.int32], sock_local: wp.array[wp.transform],
                tip_local: wp.vec3, stub_len: float, h_stand: float, grip0: wp.array[wp.transform], phase: int,
                tau: wp.array2d[float], unscrew: wp.array2d[float], depth: wp.array2d[float], min_depth: wp.array2d[float],
                max_unscrew: wp.array2d[float], top_up: wp.array[float], top_z: wp.array[float],
                body_f: wp.array[wp.spatial_vector], mocap_pos: wp.array2d[wp.vec3], mocap_quat: wp.array2d[wp.quat]):
    w, k = wp.tid()
    X_top = body_q[top_body[w]]
    sock = X_top * sock_local[k]
    zs = wp.quat_rotate(wp.transform_get_rotation(sock), wp.vec3(0.0, 0.0, 1.0))
    lb = legs[w, k]
    tip = wp.transform_point(body_q[lb], tip_local)
    dep = wp.dot(tip - wp.transform_get_translation(sock), zs)
    depth[w, k] = dep
    rel = wp.dot(wp.spatial_bottom(body_qd[lb]) - wp.spatial_bottom(body_qd[top_body[w]]), zs)
    if phase == 0:                                   # screw: hand drive of screw.screw_ctrl_kernel, no torque once seated
        tq = float(0.0)
        if dep < stub_len - 0.0003:
            tq = wp.clamp(hand_spin[1] * (hand_spin[0] - rel), -hand_spin[2], hand_spin[2])
        tau[w, k] = tq
        om = wp.spatial_bottom(body_qd[lb])
        zl = wp.quat_rotate(wp.transform_get_rotation(body_q[lb]), wp.vec3(0.0, 0.0, 1.0))
        r = wp.transform_point(body_q[lb], body_com[lb]) - wp.transform_get_translation(sock)
        v = wp.spatial_top(body_qd[lb])
        f = 2.0 * zs - hand_k[2] * (r - wp.dot(r, zs) * zs) - hand_k[3] * (v - wp.dot(v, zs) * zs)
        body_f[lb] = wp.spatial_vector(f, tq * zs + hand_k[0] * wp.cross(zl, zs) - hand_k[1] * (om - wp.dot(om, zs) * zs))
        min_depth[w, k] = 1.0e9
    else:
        body_f[lb] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        unscrew[w, k] = unscrew[w, k] - rel * 0.001    # turned back (positive = unscrewing)
        min_depth[w, k] = wp.min(min_depth[w, k], dep)
        max_unscrew[w, k] = wp.max(max_unscrew[w, k], wp.abs(unscrew[w, k]))
    if k == 0:
        up = wp.quat_rotate(wp.transform_get_rotation(X_top), wp.vec3(0.0, 0.0, 1.0))
        top_up[w] = up[2]
        top_z[w] = wp.transform_get_translation(X_top)[2]
        # gripper pose
        g0 = grip0[w]
        p0 = wp.transform_get_translation(g0)
        q0 = wp.transform_get_rotation(g0)
        if phase == 2:                                # flip: lift, turn, lower
            lift = 0.55 * smooth(t / 1.0)
            turn = wp.pi * smooth((t - 1.0) / 2.0)
            q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), turn) * q0
            z_up = p0[2] + lift
            z_end = h_stand + 0.002
            z = z_up + (z_end - z_up) * smooth((t - 3.0) / 1.4)
            mocap_pos[w, 0] = wp.vec3(p0[0], p0[1], z)
            mocap_quat[w, 0] = wp.quat(q[3], q[0], q[1], q[2])          # MuJoCo order wxyz stored in a quat
        elif phase == 4:                              # lift again
            mocap_pos[w, 0] = p0 + wp.vec3(0.0, 0.0, 0.3 * smooth((t - 6.5) / 1.5))
            mocap_quat[w, 0] = wp.quat(q0[3], q0[0], q0[1], q0[2])


@wp.kernel
def load_kernel(top_body: wp.array[wp.int32], load: float, body_f: wp.array[wp.spatial_vector]):
    body_f[top_body[wp.tid()]] = wp.spatial_vector(wp.vec3(0.0, 0.0, -load), wp.vec3(0.0))


def run_flip(nworld=16, device=None, verbose=True, max_steps=None, params=None, load=0.0):
    """params: product parameters (default the UTTER table; fad_sim.assets.utter.load_params).
    load: weight [N] on the centre of the top during the last second of the standing phase."""
    tb = newton.ModelBuilder()
    ensure_mujoco_attributes(tb)
    tb, h, _ = build_utter_convex(tb, params=params, ground=False)
    nl = len(h.legs)
    grip = tb.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()), mass=0.0, label="grip",
                       is_kinematic=True)
    tb.add_articulation([tb.add_joint_fixed(-1, grip, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()),
                                            label="grip_fix")], label="grip")
    _add_equality_constraint(tb, newton.EqType.WELD, body1=grip, body2=h.top, enabled=False, label="hold",
                             custom_attributes={"mujoco:eq_solref": wp.vec2(0.01, 1.0)})
    p = h.params
    nbw = tb.body_count
    main = newton.ModelBuilder()
    ensure_mujoco_attributes(main)
    main.add_shape_plane(body=-1, width=3.0, length=3.0, cfg=shape_cfg(main), label="floor", custom_attributes=mj_attrs())
    main.replicate(tb, world_count=nworld)
    model = main.finalize(device=device)
    dev = model.device

    # legs above their own sockets, 1.5 mm outside the mouth, start yaw differs per world
    sl = socket_local_xforms(p)
    bq = model.body_q.numpy(); jq = model.joint_q.numpy(); jqs = model.joint_q_start.numpy(); jch = model.joint_child.numpy()
    legs = np.zeros((nworld, nl), np.int32); tops = np.zeros(nworld, np.int32)
    for w in range(nworld):
        top = w * nbw + h.top; tops[w] = top
        X_top = wp.transform(wp.vec3(*bq[top][:3]), wp.quat(*bq[top][3:]))
        for k in range(nl):
            leg = w * nbw + h.legs[k]; legs[w, k] = leg
            yaw = 2 * math.pi * w / max(nworld, 1) + 0.37 * k
            X = X_top * sl[k] * wp.transform(wp.vec3(0.0, 0.0, -0.0015 - (p["leg_len"] + p["collar_t"] + p["stub_len"])),
                                             wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw))
            jnt = int(np.flatnonzero(jch == leg)[0])
            jq[jqs[jnt]:jqs[jnt] + 7] = [*X.p, *X.q]
    model.joint_q.assign(jq)
    s0, s1, ctrl = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver = make_solver(model, nconmax=NCONMAX, njmax=NJMAX)
    mj = solver.mj_model
    hold = [i for i in range(mj.neq) if mj.eq_type[i] == 1][0]
    # weld data = anchor(3), relpose(3 + quat wxyz), torquescale: grip and top coincide when it switches on
    # (Newton leaves an identity relpose at zero so MuJoCo would take the offset at qpos0 instead)
    ed = solver.mjw_model.eq_data.numpy(); ed[:, hold, :11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    solver.mjw_model.eq_data.assign(ed)
    A = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev)
    tau, unscrew, depth, mind, maxu = A(nworld, nl), A(nworld, nl), A(nworld, nl), A(nworld, nl), A(nworld, nl)
    top_up, top_z = A(nworld), A(nworld)
    grip0 = wp.zeros(nworld, dtype=wp.transform, device=dev)
    legs_wp = wp.array(legs, dtype=wp.int32, device=dev); tops_wp = wp.array(tops, dtype=wp.int32, device=dev)
    sl_wp = wp.array(sl, dtype=wp.transform, device=dev)
    tip_local = wp.vec3(0.0, 0.0, p["leg_len"] + p["collar_t"] + p["stub_len"])
    hk = wp.vec4(HAND["k_tilt"], HAND["c_tilt"], HAND["k_lat"], HAND["c_lat"])
    hs = wp.vec3(HAND["spin"], HAND["k_spin"], HAND["tau_max"])

    def set_hold(on):
        ea = solver.mjw_data.eq_active.numpy(); ea[:, hold] = on
        solver.mjw_data.eq_active.assign(ea)

    def grab():
        q = s0.body_q.numpy()[tops]
        grip0.assign(q)
        mp = solver.mjw_data.mocap_pos.numpy(); mq = solver.mjw_data.mocap_quat.numpy()
        mp[:, 0] = q[:, :3]; mq[:, 0] = q[:, [6, 3, 4, 5]]
        solver.mjw_data.mocap_pos.assign(mp); solver.mjw_data.mocap_quat.assign(mq)
        set_hold(True)

    from mujoco_warp._src.types import OverflowType as O        # dropped contacts or constraint rows make a run invalid
    dropped_bits = int(O.NEFC | O.NJMAX_NNZ | O.BROADPHASE | O.NARROWPHASE | O.CCD)
    dropped = np.zeros(nworld, np.int64)
    meter, pen = PenetrationMeter(solver, nworld), []
    phase = 0
    t0 = time.time()
    nsteps = int(round(T_END / DT)) if max_steps is None else max_steps
    stand = (np.zeros(nworld), np.zeros(nworld)); seated0 = np.zeros((nworld, nl))
    for i in range(nsteps):
        t = i * DT
        if phase == 0 and t >= T_SCREW:
            phase = 1
            unscrew.zero_()
            seated0 = depth.numpy().copy()
        if phase == 1 and t >= T_GRAB:
            grab(); phase = 2
        if phase == 2 and t >= T_DOWN:
            set_hold(False); phase = 3
        if phase == 3 and t >= T_STAND_END:
            stand = (top_up.numpy().copy(), top_z.numpy().copy())
            grab(); phase = 4
        wp.launch(flip_kernel, dim=(nworld, nl), device=dev,
                  inputs=[t - T_GRAB, s0.body_q, s0.body_qd, model.body_com, hk, hs, tops_wp, legs_wp, sl_wp, tip_local,
                          p["stub_len"], p["H"], grip0, phase],
                  outputs=[tau, unscrew, depth, mind, maxu, top_up, top_z, s0.body_f, solver.mjw_data.mocap_pos,
                           solver.mjw_data.mocap_quat])
        if load:
            down = load if phase == 3 and t >= T_STAND_END - 1.0 else 0.0
            wp.launch(load_kernel, dim=nworld, device=dev, inputs=[tops_wp, down], outputs=[s0.body_f])
        solver.step(s0, s1, ctrl, None, DT)
        s0, s1 = s1, s0
        meter.accumulate()
        if i % 100 == 99:
            pen.append((phase, meter.read_mm()))
            dropped |= solver.mjw_data.overflow.numpy() & dropped_bits
        if verbose and i % 1000 == 999:
            d = depth.numpy()
            print(f"t {t + DT:5.1f} phase {phase} depth_mm(w0) {np.round(1000 * d[0], 2).tolist()} "
                  f"unscrew_deg(w0) {np.round(np.degrees(unscrew.numpy()[0]), 2).tolist()} top_up(w0) {top_up.numpy()[0]:+.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    seat_mm = 1000 * p["stub_len"]
    min_depth = 1000 * mind.numpy(); max_unscrew = np.degrees(maxu.numpy())
    depth_loss = seat_mm - min_depth
    ok_stand = (stand[0] > 0.99) & (np.abs(stand[1] - p["H"]) < 0.02)
    finite = bool(np.all(np.isfinite(depth.numpy())))
    overflow_worlds = int((dropped != 0).sum())
    return dict(nworld=nworld, seat_mm=seat_mm, max_depth_loss_mm=float(depth_loss.max()),
                max_unscrew_deg=float(max_unscrew.max()), stand_ok_fraction=float(ok_stand.mean()),
                seated_after_screw_fraction=float(at_seat(seated0, p).mean()),
                depth_after_screw_mm=(1000 * seated0).round(2).tolist(),
                worst_world=int(np.argmax(depth_loss.max(1))), finite=finite, overflow_worlds=overflow_worlds,
                penetration={name: summary(np.array([m for ph, m in pen if ph in phs]), np.isfinite(depth.numpy()).all(1))
                             for name, phs in (("screw", (0, 1)), ("flip_and_stand", (2, 3)), ("lift", (4,)))
                             if any(ph in phs for ph, _ in pen)},
                min_depth_mm=min_depth.round(3).tolist(), max_unscrew_per_leg_deg=max_unscrew.round(2).tolist(),
                wall_s=round(time.time() - t0, 1))
