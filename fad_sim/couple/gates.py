"""Batched checks of the MAMMUT products (fad_sim.assets.mammut): many worlds, each with its own start pose and push.

  python -m fad_sim.couple.gates --product mammut_stool --device cuda:0 --nworld 1024 --out stool.json
  python -m fad_sim.couple.gates --product mammut_table --checks speed --nworld 4096

The single-world versions, which CI runs on the CPU, are in tests/newton/test_mammut_cpu.py. Here every world draws
(seeded) which part goes into which socket, the start yaw, tilt (up to 2 deg), side offset (up to 1 mm), gap (2-5 mm)
and push (1.2-2 x the press force). Half of the worlds are nominal; the others must NOT go together:

  weak   push 0.3-0.8 x the press force: no click, slide < 5 mm of 10-35 mm
  yaw    keyed joints, start yaw at least 5 deg outside the key window: never caught
  back   screws, turned the wrong way: never caught, or backed out again

Checks, where the product has the joint: legs (press; the chair is pushed by hand, then hammered), caps, backrest,
screw_leg (screw into a leg), screw_top (leg + screw into the top), hold (assembled and upright: 343 N at a random
point within 8 cm of the centre, then 50 N pulling a random leg out of the top), speed (assembled, no forces).
A world with a NaN counts as a failure; a check that dropped contacts (overflow) does not count.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import warp as wp

import newton

from ..assets.mammut import FLIP, PRODUCTS, add_mammut, load_mammut
from ..assets.utter import ensure_mujoco_attributes, mj_attrs, shape_cfg
from ..thread.convex import make_solver
from ..thread.penetration import dropped_contacts
from .drive import Drive
from .joint import Coupling, seat_parts

DT = 0.001
CHUNK = 10                       # physics steps per captured graph (even, and a multiple of Drive.update_every)
LOAD_N, LOAD_R, PULL_N = 343.0, 0.08, 50.0
HAMMER = (3000.0, 0.003, 15)     # force [N], length [s], period in chunks (0.15 s)
SCREW_HAND = dict(c_tilt=0.005, k_spin=0.01, tau_max=0.1)       # a light part, as in test_mammut_cpu.py
# a 10 g cap (inertia 1-3e-6 kg m^2): the default hand damps it so hard that a tilted cap goes unstable at dt 1 ms
CAP_HAND = dict(k_tilt=0.1, c_tilt=5e-4, k_spin=5e-4, tau_max=0.1)
NJMAX = 6144                     # a loaded chair with all four leg shoulders on the seat needs about 4100 rows
WEAK_MM = 5.0                    # slide of a part pushed too weakly: up to 3 mm at the catch, plus the way it coasts
BACK_WEAK_MM = 8.0               # the 0.5 kg backrest comes down with its own weight and coasts further (seat 34.8 mm)
NCCDMAX = 256                    # convex-pair scratch per world (MJWarp allocates it at every collision pass)
Z = wp.vec3(0.0, 0.0, 1.0)


def X(r) -> wp.transform:
    return wp.transform(wp.vec3(*map(float, r[:3])), wp.quat(*map(float, r[3:])))


def qrot(q, v):
    """Rotate v [..., 3] by q [..., 4] (x, y, z, w)."""
    t = 2.0 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def rel_pos(a, b):
    """Position of transforms b in the frames a, both [..., 7]."""
    qi = a[..., 3:] * np.array([-1.0, -1.0, -1.0, 1.0])
    return qrot(qi, b[..., :3] - a[..., :3])


@wp.kernel
def peak_kernel(n: wp.array[int], peak: wp.array[int]):
    i = wp.tid()
    peak[i] = wp.max(peak[i], n[i])


@wp.kernel
def add_force_kernel(body: wp.array[wp.int32], f: wp.array[wp.spatial_vector], body_f: wp.array[wp.spatial_vector]):
    i = wp.tid()
    wp.atomic_add(body_f, body[i], f[i])


class Bench:
    """n worlds of one product with the coupling logic, an optional hand (Drive) and optional outside forces."""

    def __init__(self, p, n, device, upright, seats=None, nconmax=1024, njmax=NJMAX):
        self.p, self.n = p, n
        tb = newton.ModelBuilder()
        ensure_mujoco_attributes(tb)
        top = wp.transform(wp.vec3(0.0, 0.0, p["H"] + 0.002), wp.quat_identity()) if upright else \
            wp.transform(wp.vec3(0.0, 0.0, 0.0005), FLIP)
        self.h = h = add_mammut(tb, p, top_xform=top)
        self.nbw = tb.body_count
        main = newton.ModelBuilder()
        ensure_mujoco_attributes(main)
        main.add_shape_plane(body=-1, width=6.0, length=6.0, cfg=shape_cfg(main), custom_attributes=mj_attrs())
        main.replicate(tb, world_count=n)
        main._find_shape_contact_pairs = lambda model, **kw: None      # MuJoCo contacts: the pair list is never read
        self.model = m = main.finalize(device=device)
        self.s = [m.state(), m.state()]
        self.ctrl = m.control()
        newton.eval_fk(m, m.joint_q, m.joint_qd, self.s[0])
        self.solver = make_solver(m, nconmax=nconmax, njmax=njmax)
        d = self.solver.mjw_data
        d.naccdmax = min(d.naconmax, NCCDMAX * n)
        self.cp = Coupling(m, self.solver, h.coupling, self.nbw, n)
        self.drive, self.force, self.graphs = None, None, {}
        self.rows = wp.zeros(n, dtype=int, device=m.device)            # most constraint rows so far, per world
        self.nq = m.joint_coord_count // n
        ch, qs = m.joint_child.numpy(), m.joint_q_start.numpy()
        self.q0 = {int(ch[j]): int(qs[j]) for j in range(m.joint_count // n)}     # template body -> joint_q offset
        if seats:
            seat_parts(m, self.s[0], self.cp, seats(h))                # world 0, then the same in every world
            cp, mm = self.cp, self.solver.mjw_model
            for a, rows in ((self.s[0].joint_q, n), (cp.engaged, n), (cp.locked, n), (cp.tip_busy, n), (d.eq_active, n), (mm.eq_data, n)):
                v = a.numpy()
                w = v.reshape(rows, -1)
                w[:] = w[0]
                a.assign(w.reshape(v.shape))
            m.joint_q.assign(self.s[0].joint_q)
            newton.eval_fk(m, m.joint_q, m.joint_qd, self.s[0])
        self.pose0 = self.s[0].body_q.numpy().reshape(n, self.nbw, 7)[0].copy()   # start poses, the same in every world

    def set_poses(self, poses):
        """poses[w] = {template body: transform}: move free parts before the first step."""
        jq = self.s[0].joint_q.numpy().reshape(self.n, self.nq)
        for w, row in enumerate(poses):
            for b, x in row.items():
                jq[w, self.q0[b]:self.q0[b] + 7] = [*x.p, *x.q]
        self.s[0].joint_q.assign(jq.reshape(-1))
        self.model.joint_q.assign(self.s[0].joint_q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.s[0])

    def set_force(self, body, f):
        """Constant wrenches (force, torque about the centre of mass; world frame) on global bodies; [] removes them."""
        self.force = None if len(body) == 0 else \
            (wp.array(np.asarray(body, np.int32), dtype=wp.int32, device=self.model.device),
             wp.array(np.asarray(f, np.float32), dtype=wp.spatial_vector, device=self.model.device))
        self.graphs = {}

    def _chunk(self, blow):
        d = self.solver.mjw_data
        if self.drive is not None:
            self.drive._i = 0
            self.drive.pulse = wp.vec3(1.0, HAMMER[0], HAMMER[1]) if blow else wp.vec3(0.0, 0.0, 0.0)
        for i in range(CHUNK):
            s0, s1 = self.s
            s0.body_f.zero_()
            self.cp.update(s0)
            if self.drive is not None:
                self.drive.apply(self.model, s0, i * DT, DT)
            if self.force is not None:
                wp.launch(add_force_kernel, dim=len(self.force[0]), device=self.model.device, inputs=[*self.force, s0.body_f])
            self.solver.step(s0, s1, self.ctrl, None, DT)
            wp.launch(peak_kernel, dim=self.n, device=self.model.device, inputs=[d.nefc, self.rows])
            self.s = [s1, s0]

    def run(self, seconds, hammer=False):
        for c in range(int(round(seconds / DT / CHUNK))):
            blow = hammer and c % HAMMER[2] == 0
            if not self.model.device.is_cuda:
                self._chunk(blow)
                continue
            if blow not in self.graphs:
                with wp.ScopedCapture(self.model.device) as cap:
                    self._chunk(blow)
                self.graphs[blow] = cap.graph
            wp.capture_launch(self.graphs[blow])

    def poses(self):
        return self.s[0].body_q.numpy().reshape(self.n, self.nbw, 7)

    def finite(self):
        return np.isfinite(self.poses()).all((1, 2)) & np.isfinite(self.s[0].body_qd.numpy().reshape(self.n, -1)).all(1)

    def slots(self, names):
        """engaged, locked, slide [mm] of socket names[w][i] in world w, each [n, len(names[0])]."""
        idx = np.array([[self.cp.index[(w, nm)] for nm in row] for w, row in enumerate(names)])
        st = self.cp.status()
        return st["engaged"][idx], st["locked"][idx], 1000.0 * self.cp.slide(self.s[0])[idx]

    def base(self):
        return dict(nan_worlds=int((~self.finite()).sum()), overflow_worlds=int(dropped_contacts(self.solver).sum()),
                    rows_peak=int(self.rows.numpy().max()))


class Draw:
    """Per-world start errors of one part in front of its socket."""

    def __init__(self, rng, n, yaw_deg):
        self.yaw = np.radians(yaw_deg)
        self.tilt = np.radians(rng.uniform(0, 2.0, n))
        self.az = rng.uniform(0, 2 * np.pi, n)
        r, a = rng.uniform(0, 0.001, n), rng.uniform(0, 2 * np.pi, n)
        self.xy = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        self.gap = rng.uniform(0.002, 0.005, n)

    def xform(self, w, gap=None) -> wp.transform:
        q = wp.quat_from_axis_angle(wp.vec3(math.cos(self.az[w]), math.sin(self.az[w]), 0.0), float(self.tilt[w]))
        g = self.gap[w] if gap is None else gap
        return wp.transform(wp.vec3(float(self.xy[w, 0]), float(self.xy[w, 1]), -float(g)),
                            wp.quat_from_axis_angle(Z, float(self.yaw[w])) * q)


def modes(n, *bad):
    """Half of the worlds nominal, the rest shared by the named bad cases."""
    m = np.array(["nominal"] * n, dtype=object)
    for i, b in enumerate(bad):
        m[n // 2 + i::len(bad)][:] = b
    return m


def key_yaw(rng, mode, key_deg):
    """Start yaw [deg]: inside 60 % of the key window, or at least 5 deg outside it for mode "yaw"."""
    n = len(mode)
    out = rng.uniform(key_deg + 5.0, 360.0 - key_deg - 5.0, n)
    return np.where(mode == "yaw", out, rng.uniform(-0.6 * key_deg, 0.6 * key_deg, n))


def push_scale(rng, mode):
    return np.where(mode == "weak", rng.uniform(0.3, 0.8, len(mode)), rng.uniform(1.2, 2.0, len(mode)))


def report(b, mode, ok, info, t0):
    """Counts per mode, and the start values of failed worlds. ok [n] or [n, parts] is what should hold for the mode."""
    ok = np.asarray(ok).reshape(b.n, -1) & b.finite()[:, None]
    out = dict(modes={m: f"{int(ok[mode == m].sum())}/{ok[mode == m].size}" for m in dict.fromkeys(mode)}, **b.base())
    bad = np.argwhere(~ok)
    out["failed"] = [dict(world=int(w), part=int(i), mode=mode[w], **{k: round(float(np.reshape(v, (b.n, -1))[w, min(i, np.reshape(v, (b.n, -1)).shape[1] - 1)]), 3)
                                                                     for k, v in info.items()}) for w, i in bad[:40]]
    out["wall_s"] = round(time.time() - t0, 1)
    out["ok"] = bool(ok.all() and out["overflow_worlds"] == 0)
    return out


def check_legs(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=False)
    h, nl = b.h, p["n_legs"]
    mode = modes(n, "weak", "yaw")
    j, k = rng.integers(nl, size=n), rng.integers(nl, size=n)
    d, c = Draw(rng, n, key_yaw(rng, mode, p["key_deg"])), push_scale(rng, mode)
    X_top, inv = X(b.pose0[h.top]), wp.transform_inverse(h.tips["leg"])
    b.set_poses([{h.legs[j[w]]: X_top * h.sock_xforms[h.sockets[k[w]]] * d.xform(w) * inv} for w in range(n)])
    b.drive = Drive(b.model, [w * b.nbw + h.legs[j[w]] for w in range(n)], [h.tips["leg"]] * n, [w * b.nbw + h.top for w in range(n)],
                    [h.sock_xforms[h.sockets[i]] for i in k], push=5.0)
    names = [[h.sockets[i]] for i in k]
    b.run(0.3)
    b.drive.set(push=c * p["press_force"])
    b.run(1.5)
    en, lk, sl = b.slots(names)
    info = dict(leg=j, socket=k, yaw_deg=np.degrees(d.yaw), tilt_deg=np.degrees(d.tilt), push_n=c * p["press_force"], slide_mm=sl, engaged=en)
    weak, yaw = (lk == 0) & (sl < WEAK_MM), (lk == 0) & (en < 0)
    M = mode[:, None]
    if p.get("press_force2") is None:
        return dict(legs=report(b, mode, np.where(M == "nominal", (lk == 1) & (en == j[:, None]), np.where(M == "weak", weak, yaw)), info, t0))
    s = 1000 * p["stage_depth"]
    hand = np.where(M == "nominal", (lk == 0) & (sl > s - 1) & (sl < s + 5), np.where(M == "weak", weak, yaw))
    out = dict(legs_hand=report(b, mode, hand, info, t0))
    t0 = time.time()
    b.run(1.5, hammer=True)
    en, lk, sl = b.slots(names)
    info.update(slide_mm=sl, engaged=en)
    # a leg that was pushed too weakly is still aligned: the blows may drive it home, so only its key matters
    mode2 = np.where(mode == "weak", "weak_then_hammer", mode)
    out["legs_hammer"] = report(b, mode2, np.where(M == "yaw", (lk == 0) & (en < 0), (lk == 1) & (en == j[:, None])), info, t0)
    return out


def check_caps(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=False, seats=lambda h: h.assembled_seats(0, caps=False, backrest=False))
    h, nl = b.h, p["n_legs"]
    mode = modes(n, "weak")
    perm = np.stack([rng.permutation(nl) for _ in range(n)])           # cap perm[w, k] goes onto leg k
    ds = [Draw(rng, n, rng.uniform(0, 360, n)) for _ in range(nl)]
    c = push_scale(rng, mode)
    inv = wp.transform_inverse(h.tips["cap"])
    foot = [X(b.pose0[h.legs[k]]) * h.sock_xforms[h.cap_sockets[k]] for k in range(nl)]
    b.set_poses([{h.caps[perm[w, k]]: foot[k] * ds[k].xform(w) * inv for k in range(nl)} for w in range(n)])
    b.drive = Drive(b.model, [w * b.nbw + h.caps[perm[w, k]] for w in range(n) for k in range(nl)], [h.tips["cap"]] * (n * nl),
                    [w * b.nbw + h.legs[k] for w in range(n) for k in range(nl)],
                    [h.sock_xforms[h.cap_sockets[k]] for w in range(n) for k in range(nl)], push=5.0, hand=CAP_HAND, update_every=1)
    b.run(0.3)
    F = c * p["cap"]["press_force"]
    b.drive.set(push=np.repeat(F, nl))
    b.run(1.0)
    en, lk, sl = b.slots([h.cap_sockets] * n)
    ok = np.where(mode[:, None] == "nominal", (lk == 1) & (en == perm), (lk == 0) & (sl < WEAK_MM))
    return dict(caps=report(b, mode, ok, dict(push_n=F, tilt_deg=np.degrees(np.stack([d.tilt for d in ds], 1)), slide_mm=sl, engaged=en), t0))


def check_backrest(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=True, seats=lambda h: h.assembled_seats(0, backrest=False))
    h, B = b.h, p["backrest"]
    mode = modes(n, "weak", "yaw")
    yaw = np.where((mode == "yaw") & (rng.random(n) < 0.5), 180.0, key_yaw(rng, mode, B["key_deg"]))      # half of them back to front
    d, F = Draw(rng, n, yaw), push_scale(rng, mode) * B["press_force"]
    mouth, inv = X(b.pose0[h.top]) * h.sock_xforms["back"], wp.transform_inverse(h.tips["back"])
    b.set_poses([{h.backrest: mouth * d.xform(w) * inv} for w in range(n)])
    b.drive = Drive(b.model, [w * b.nbw + h.backrest for w in range(n)], [h.tips["back"]] * n, [w * b.nbw + h.top for w in range(n)],
                    [h.sock_xforms["back"]] * n, push=5.0)
    b.run(0.3)
    b.drive.set(push=F)
    b.run(1.5)
    en, lk, sl = b.slots([["back"]] * n)
    M = mode[:, None]
    ok = np.where(M == "nominal", lk == 1, np.where(M == "weak", (lk == 0) & (sl < BACK_WEAK_MM), (lk == 0) & (en < 0)))
    return dict(backrest=report(b, mode, ok, dict(yaw_deg=yaw, tilt_deg=np.degrees(d.tilt), push_n=F, slide_mm=sl, engaged=en), t0))


def check_screw_leg(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=False)
    h, nl, Lb = b.h, p["n_legs"], p["leg_body_len"]
    mode = modes(n, "back")
    j, k = rng.integers(nl, size=n), rng.integers(nl, size=n)          # screw j into leg k
    d, push = Draw(rng, n, rng.uniform(0, 360, n)), rng.uniform(1.0, 4.0, n)
    leg = wp.transform(wp.vec3(0.6, 0.0, (p["cap"]["stub_len"] if "cap" in p else 0.0) + 0.0005), wp.quat_identity())
    sock, inv = h.sock_xforms[h.leg_sockets[0]], wp.transform_inverse(h.tips["screw_lo"])
    b.set_poses([{h.legs[k[w]]: leg, h.screws[j[w]]: leg * sock * d.xform(w) * inv} for w in range(n)])
    hold = wp.transform(wp.vec3(*leg.p) + wp.vec3(0.0, 0.0, Lb), wp.quat_identity())
    spin = np.where(mode == "back", -2 * math.pi, 2 * math.pi)
    b.drive = Drive(b.model, [w * b.nbw + h.screws[j[w]] for w in range(n)] + [w * b.nbw + h.legs[k[w]] for w in range(n)],
                    [h.tips["screw_lo"]] * n + [h.tips["leg"]] * n, [w * b.nbw + h.legs[k[w]] for w in range(n)] + [-1] * n,
                    [sock] * n + [hold] * n, push=np.r_[push, np.zeros(n)], spin=np.r_[spin, np.zeros(n)], hand=SCREW_HAND, update_every=1)
    b.run(12.0)
    en, _, sl = b.slots([[h.leg_sockets[i]] for i in k])
    seat = 1000 * (p["screw"]["len_lo"] - p["seat_gap"])
    ok = np.where(mode[:, None] == "nominal", (en == j[:, None]) & (sl > seat - 0.3), sl < 1.0)
    info = dict(push_n=push, yaw_deg=np.degrees(d.yaw), tilt_deg=np.degrees(d.tilt), slide_mm=sl, engaged=en,
                turns=b.drive.turns.numpy()[:n])
    return dict(screw_leg=report(b, mode, ok, info, t0))


def check_screw_top(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=False, seats=lambda h: [(0, h.leg_sockets[0], 0, "host")])
    h = b.h
    mode = modes(n, "back")
    k = rng.integers(p["n_legs"], size=n)
    d, push = Draw(rng, n, rng.uniform(0, 360, n)), rng.uniform(1.0, 4.0, n)
    rel = wp.transform_inverse(X(b.pose0[h.screws[0]])) * X(b.pose0[h.legs[0]])      # leg in the screw frame, thread seated
    X_top, inv = X(b.pose0[h.top]), wp.transform_inverse(h.tips["screw_hi"])
    rows = []
    for w in range(n):
        s = X_top * h.sock_xforms[h.sockets[k[w]]] * d.xform(w) * inv
        rows.append({h.screws[0]: s, h.legs[0]: s * rel})
    b.set_poses(rows)
    tip = wp.transform_inverse(rel) * h.tips["screw_hi"]
    spin = np.where(mode == "back", -2 * math.pi, 2 * math.pi)
    b.drive = Drive(b.model, [w * b.nbw + h.legs[0] for w in range(n)], [tip] * n, [w * b.nbw + h.top for w in range(n)],
                    [h.sock_xforms[h.sockets[i]] for i in k], push=push, spin=spin)
    b.run(13.0)
    en, _, sl = b.slots([[h.sockets[i], h.leg_sockets[0]] for i in k])
    S, g = p["screw"], p["seat_gap"]
    good = (en >= 0).all(1) & (sl[:, 0] > 1000 * (S["len_hi"] - g) - 0.3) & (sl[:, 1] > 1000 * (S["len_lo"] - g) - 0.3)
    ok = np.where(mode == "nominal", good, sl[:, 0] < 1.0)
    info = dict(socket=k, push_n=push, tilt_deg=np.degrees(d.tilt), slide_top_mm=sl[:, 0], slide_leg_mm=sl[:, 1], engaged=en[:, 0],
                turns=b.drive.turns.numpy())
    return dict(screw_top=report(b, mode, ok, info, t0))


def check_hold(p, n, dev, rng):
    t0 = time.time()
    b = Bench(p, n, dev, upright=True, seats=lambda h: h.assembled_seats(0))
    h, nl = b.h, p["n_legs"]
    parts = h.legs + h.caps + h.screws + ([h.backrest] if h.backrest >= 0 else [])
    mode = np.array(["nominal"] * n, dtype=object)
    seated = lambda: (b.cp.status()["engaged"].reshape(n, -1) >= 0).all(1)
    offs = lambda q: rel_pos(q[:, [h.top]], q[:, parts])
    b.run(1.0)
    q = b.poses().copy()
    z0, o0 = q[:, h.top, 2], offs(q)
    up = qrot(q[:, h.top, 3:], np.array([0.0, 0.0, 1.0]))[:, 2]
    out = dict(stand=report(b, mode, (np.abs(z0 - p["H"]) < 0.01) & (up > 0.999) & seated(), dict(z_m=z0, up=up), t0))
    com = b.model.body_com.numpy()[:b.nbw]
    r, a = LOAD_R * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
    f = np.zeros((n, 3)); f[:, 2] = -LOAD_N
    arm = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    tops = np.arange(n) * b.nbw + h.top

    def judge(t0, q, extra):
        sag, off = 1000 * (z0 - q[:, h.top, 2]), 1000 * np.linalg.norm(offs(q) - o0, axis=-1).max(1)
        rep = report(b, mode, seated() & (sag < 5.0) & (off < 2.0), dict(sag_mm=sag, part_offset_mm=off, **extra), t0)
        return dict(rep, max_sag_mm=round(float(np.nanmax(sag)), 2), max_part_offset_mm=round(float(np.nanmax(off)), 2))

    t0 = time.time()
    b.set_force(tops, np.concatenate([f, np.cross(arm, f)], 1))
    b.run(1.0)
    out["load"] = judge(t0, b.poses(), dict(load_r_mm=1000 * r))
    # pull one leg out along its socket axis; the top gets the opposite wrench, so the piece stays put
    t0 = time.time()
    k = rng.integers(nl, size=n)
    q = b.poses()
    axis = np.array([list(wp.quat_rotate(h.sock_xforms[s].q, Z)) for s in h.sockets])[k]
    ax = qrot(q[:, h.top, 3:], axis)
    leg = np.array(h.legs)[k]
    ql = q[np.arange(n), leg]
    pl = ql[:, :3] + qrot(ql[:, 3:], com[leg])
    pt = q[:, h.top, :3] + qrot(q[:, h.top, 3:], com[h.top][None])
    F = -PULL_N * ax
    b.set_force(np.r_[np.arange(n) * b.nbw + leg, tops],
                np.concatenate([np.concatenate([F, np.zeros((n, 3))], 1), np.concatenate([-F, np.cross(pl - pt, -F)], 1)]))
    b.run(1.0)
    out["pull"] = judge(t0, b.poses(), dict(leg=k))
    return out


def check_speed(p, n, dev, rng):
    b = Bench(p, n, dev, upright=True, seats=lambda h: h.assembled_seats(0))
    b.run(0.5)
    wp.synchronize()
    t0 = time.time()
    b.run(1.0)
    b.poses()
    dt = time.time() - t0
    d = wp.get_device(dev)
    mem = wp.get_mempool_used_mem_high(d) / 2**30 if d.is_cuda and wp.is_mempool_enabled(d) else None
    r = dict(nworld=n, steps_per_s=round(n * 1.0 / DT / dt), warp_peak_gb=mem and round(mem, 2),
             contacts_per_world=round(float(b.solver.mjw_data.nacon.numpy()[0]) / n, 1),
             bodies=b.nbw, shapes=b.model.shape_count // n, **b.base())
    return dict(speed=dict(r, ok=r["nan_worlds"] == 0 and r["overflow_worlds"] == 0))


CHECKS = dict(legs=check_legs, caps=check_caps, backrest=check_backrest, screw_leg=check_screw_leg, screw_top=check_screw_top,
              hold=check_hold, speed=check_speed)


def checks_for(p):
    screw = p["joint"] == "screw"
    return (["screw_leg", "screw_top"] if screw else ["legs"]) + (["caps"] if "cap" in p else []) + \
        (["backrest"] if "backrest" in p else []) + ["hold"]


def main():
    from ..thread.gates import meta
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", default="mammut_stool", choices=list(PRODUCTS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--checks", default="", help="comma-separated; default every check of the product except speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    p, out = load_mammut(a.product), {}
    for name in (a.checks.split(",") if a.checks else checks_for(p)):
        r = CHECKS[name](p, a.nworld, a.device, np.random.default_rng([a.seed, list(CHECKS).index(name)]))
        out.update(r)
        for k, v in r.items():
            print(a.product, k, json.dumps({x: y for x, y in v.items() if x != "failed"}), *v.get("failed", [])[:3], flush=True)
        doc = dict(product=a.product, nworld=a.nworld, seed=a.seed, checks=out, ok=all(v["ok"] for v in out.values()), meta=meta(a.device))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(doc, open(a.out, "w"), indent=1, default=float)
    print(a.product, "ok", doc["ok"])


if __name__ == "__main__":
    main()
