"""G4 (penetration during seating) and G5 (Static / Idle: zero action does nothing).

  python -m fad_sim.bench.checks g4 --backend cpu --nworld 2 --seconds 1
  python -m fad_sim.bench.checks g5 --backend mjwarp --device cuda:0 --nworld 1024
"""
import argparse
import json

import numpy as np

from . import backend as B
from . import scene as S


def _pen_mm(min_dist):
    """Penetration depth (mm, >= 0) from a minimum signed contact distance (m); inf (no contact) -> 0."""
    x = np.where(np.isfinite(min_dist), -min_dist, 0.0)
    return 1000 * np.maximum(x, 0.0)


def g4_penetration(be, seconds=2.0, push=2.0, decim=5, pairs=None, yaws=None):
    """Batched seating (one leg per world, torque + push as in tests/test_convex_thread.py) with the
    deepest contact penetration logged after every physics step.

    The gate metric is the thread contacts (geoms on the thread bit: ridge pieces, leg cores, bore walls):
    max over worlds and steps (NaN worlds excluded and counted) and the 99th percentile of the per-world,
    per-control-interval maxima. *_all_mm include every contact; there the legs lying on the floor
    dominate (about 0.6 mm, soft floor contact). Also: contact-buffer overflow
    steps, the largest contact count of one world, and the seated fraction at the end.
    """
    m, N = be.m, be.nworld
    ids = S.Ids(m)
    Q, pairs, yaws = S.screw_start(m, N, pairs, yaws)
    k, j = pairs[:, 0], pairs[:, 1]
    be.reset(Q)
    xfrc = np.zeros((N, m.nbody, 6)); w = np.arange(N)
    pen, pen_thr, ovf, ncon = [], [], np.zeros(N, int), np.zeros(N, int)
    nan = np.zeros(N, bool)
    for _ in range(int(round(seconds / be.dt / decim))):
        st = S.read(be)
        z = S.socket_axis(st, ids, k)
        tau = S.torque_push_law(S.rel_spin(st, ids, k, j))
        xfrc[w, ids.leg[j], 0:3] = push * z
        xfrc[w, ids.leg[j], 3:6] = tau[:, None] * z
        be.set("xfrc_applied", xfrc)
        be.step(decim)
        cs = be.contact_stats(clear=True)
        nan |= ~np.isfinite(be.get("qpos")).all(-1)
        pen.append(_pen_mm(cs["min_dist"])); pen_thr.append(_pen_mm(cs["min_dist_mask"]))
        ovf += cs["overflow_steps"]; ncon = np.maximum(ncon, cs["ncon_max"])
    st = S.read(be)
    dep = S.depth(st, ids, k, j)
    pen, pen_thr = np.array(pen)[:, ~nan], np.array(pen_thr)[:, ~nan]
    ok = ~nan & np.isfinite(dep)
    return dict(
        max_penetration_mm=float(pen_thr.max()) if pen_thr.size else float("nan"),
        p99_penetration_mm=float(np.percentile(pen_thr, 99)) if pen_thr.size else float("nan"),
        worst_world=int(np.argmax(pen_thr.max(0))) if pen_thr.size else -1,
        max_penetration_all_mm=float(pen.max()) if pen.size else float("nan"),
        p99_penetration_all_mm=float(np.percentile(pen, 99)) if pen.size else float("nan"),
        nconmax_overflow_count=int(ovf.sum()), worlds_with_overflow=int((ovf > 0).sum()),
        ncon_max_per_world=int(ncon.max()), nan_worlds=int(nan.sum()), nworld=N,
        seated_fraction=float((dep[ok] > S.SEAT - S.SEATED_TOL).sum() / N),
        params=dict(seconds=seconds, push_N=push, control_every_steps=decim, dt=be.dt))


def seated_state(m, screw_s=3.0, decim=5, yaw=0.0):
    """qpos with all four legs screwed into their own sockets (MuJoCo CPU, as tests/test_flip.py), velocities
    left out on purpose: G5 restarts from this snapshot at rest, as a saved reset state would."""
    be = B.MujocoCpu(m, 1)
    ids = S.Ids(m); d0 = S.initial_qpos(m)
    q = d0.qpos.copy()
    for kk in range(4):
        pos, quat = S.mouth_pose(d0, ids, kk, yaw)
        a = ids.leg_qadr[kk]; q[a:a + 3] = pos; q[a + 3:a + 7] = quat
    be.reset(q[None])
    xfrc = np.zeros((1, m.nbody, 6))
    for _ in range(int(round(screw_s / be.dt / decim))):
        st = S.read(be)
        for kk in range(4):
            kv, jv = np.array([kk]), np.array([kk])
            z = S.socket_axis(st, ids, kv)[0]
            dep = S.depth(st, ids, kv, jv)[0]
            tau = S.torque_push_law(S.rel_spin(st, ids, kv, jv))[0] if dep < S.SEAT - 0.0003 else 0.0
            xfrc[0, ids.leg[kk]] = np.r_[2 * z, tau * z]
        be.set("xfrc_applied", xfrc)
        be.step(decim)
    be.set("xfrc_applied", 0 * xfrc)
    be.step(int(0.5 / be.dt))                 # let go and settle, as in tests/test_flip.py
    st = S.read(be)
    seated = S.depth(st, ids, np.arange(4), np.arange(4), np.zeros(4, int)) > S.SEAT - S.SEATED_TOL
    return be.get("qpos")[0], seated


def g5_idle(be, seconds=2.0, scenarios=("initial", "seated"), sample_every=10, seated_qpos=None):
    """Zero action for `seconds` from a reset state; nothing may move.

    initial : the scene's start state (top upside down on the floor, legs lying beside it)
    seated  : all four legs screwed in, saved as qpos and restarted with zero velocity (a saved reset state)

    Drift of a free body = max over time of max(|origin shift|, |COM shift|); the gate metric is the
    largest over bodies, scenarios and worlds. The rotation (deg) is reported alongside.
    """
    m, N = be.m, be.nworld
    ids = S.Ids(m); fb = ids.free_bodies
    out = {}
    for sc in scenarios:
        if sc == "initial":
            q = S.initial_qpos(m).qpos
            extra = {}
        elif sc == "seated":
            if seated_qpos is None:
                seated_qpos, seated = seated_state(m)
            else:
                seated = None
            q = seated_qpos
            extra = dict(legs_seated_in_snapshot=None if seated is None else int(seated.sum()))
        else:
            raise ValueError(sc)
        be.reset(np.repeat(np.asarray(q)[None], N, 0))
        be.set("xfrc_applied", np.zeros((N, m.nbody, 6)))
        p0, c0, q0 = be.get("xpos")[:, fb], be.get("xipos")[:, fb], be.get("xquat")[:, fb]
        drift = np.zeros((N, len(fb))); rot = np.zeros((N, len(fb)))
        for _ in range(int(round(seconds / be.dt / sample_every))):
            be.step(sample_every)
            p, c, qq = be.get("xpos")[:, fb], be.get("xipos")[:, fb], be.get("xquat")[:, fb]
            dd = np.maximum(np.linalg.norm(p - p0, axis=-1), np.linalg.norm(c - c0, axis=-1))
            drift = np.maximum(drift, np.nan_to_num(dd, nan=np.inf))
            rot = np.maximum(rot, np.degrees(B.quat_angle(qq, q0)))
        wb = np.unravel_index(np.argmax(drift), drift.shape)
        out[sc] = dict(max_body_drift_mm=float(1000 * drift.max()), worst_body=m.body(int(fb[wb[1]])).name,
                       max_rot_deg=float(rot.max()), mean_max_drift_mm=float(1000 * drift.max(1).mean()), **extra)
    return dict(max_body_drift_mm=max(v["max_body_drift_mm"] for v in out.values()), scenarios=out, nworld=N,
                params=dict(seconds=seconds, action="zero", dt=be.dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["g4", "g5"])
    ap.add_argument("--backend", default="cpu", choices=["cpu", "mjwarp", "newton"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--nconmax", type=int, default=1024)
    a = ap.parse_args()
    m = S.build()
    be = B.make(a.backend, m, a.nworld, S.thread_mask(m), a.device, nconmax=a.nconmax)
    r = g4_penetration(be, a.seconds) if a.check == "g4" else g5_idle(be, a.seconds)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
