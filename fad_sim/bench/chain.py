"""Chained evaluation: all four legs, one after another, with no reset in between (HolidayFactory 24/7-Bench style).

Every world starts from the scene's start state (top upside down on the floor, legs lying beside it) and
runs one scripted episode within a sim-time budget:

  for leg j in `order` (into socket j):
    grab     a mocap "hand" takes the leg where it lies (weld, identity relpose)
    lift     straight up to Z_CARRY
    move     to 3 cm above socket j's mouth, leg axis on the socket axis, random start yaw (slerp)
    descend  to 1.5 mm outside the mouth
    screw    weld off; torque + push (tests/test_convex_thread.py law) until the tip is seated
    settle   no wrench for SETTLE_S, then judge the leg

Per leg the outcome is completed (seated after settling), failed (not seated after SCREW_TIMEOUT_S, fell out
of the mouth, or NaN), or unfinished (the budget ran out first). A failed leg is left where it is and the
episode goes on with the next leg, as a reset-free run would. At the end every completed leg is checked
again; a leg that came out since ("undone") makes the chain fail.

Reported (rates with their denominator): chain success (all four completed and none undone), per-leg success,
the per-leg rate to the 4th power next to the observed chain rate, time to finish the chain, and screw work
(sum of |tau . omega| + |F . v| of the applied wrench, J; the transport by the kinematic hand is not counted).

  python -m fad_sim.bench.chain --backend cpu --nworld 1
  python -m fad_sim.bench.chain --backend mjwarp --device cuda:0 --nworld 1024
"""
import argparse
import json
import math

import numpy as np

from . import backend as B
from . import scene as S

GRAB, LIFT, MOVE, DESCEND, SCREW, SETTLE, DONE = range(7)
PHASE_S = {LIFT: 0.4, MOVE: 1.2, DESCEND: 0.4}
Z_CARRY = 0.65                 # foot height while carrying (m); the leg tip stays > 0.15 m above the top
ABOVE = 0.03                   # pre-insert gap above the mouth (m)
SCREW_TIMEOUT_S = 5.0          # tests/test_flip.py seats four legs in 3 s
SETTLE_S = 0.2
FELL_OUT = -0.02               # tip more than 2 cm outside the mouth during the screw phase
UNTRIED, COMPLETED, FAILED, UNFINISHED = 0, 1, 2, 3
REASONS = ("timeout", "fell_out", "nan", "not_seated_after_settle")


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def slerp(q0, q1, s):
    d = (q0 * q1).sum(-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1); d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1)); sn = np.sin(th)
    s = s[:, None]
    a = np.where(sn > 1e-6, np.sin((1 - s) * th) / np.where(sn > 1e-6, sn, 1), 1 - s)
    b = np.where(sn > 1e-6, np.sin(s * th) / np.where(sn > 1e-6, sn, 1), s)
    q = a * q0 + b * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def run(be, order=(0, 1, 2, 3), budget_s=30.0, seed=0, decim=5, push=2.0):
    m, N, dt = be.m, be.nworld, be.dt
    ids = S.Ids(m)
    assert ids.hand_eq is not None, "build the model with hand=True"
    d0 = S.initial_qpos(m)
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(0, 2 * math.pi, (N, 4))
    order = np.array(order)
    be.reset(np.repeat(d0.qpos[None], N, 0))
    w = np.arange(N)
    # targets per (world, leg): pre-insert and mouth poses
    mouth_p = np.zeros((N, 4, 3)); mouth_q = np.zeros((N, 4, 4)); pre_p = np.zeros((N, 4, 3))
    for n in range(N):
        for j in range(4):
            mouth_p[n, j], mouth_q[n, j] = S.mouth_pose(d0, ids, j, yaw[n, j])
            pre_p[n, j], _ = S.mouth_pose(d0, ids, j, yaw[n, j], gap=ABOVE)
    slot = np.zeros(N, int)               # index into order
    phase = np.full(N, GRAB); t0 = np.zeros(N)
    status = np.full((N, 4), UNTRIED); t_end = np.full((N, 4), np.nan); t_start = np.full((N, 4), np.nan)
    work = np.zeros((N, 4)); reason = np.full((N, 4), -1)
    grab_p = np.zeros((N, 3)); grab_q = np.zeros((N, 4))
    mocap_p = np.zeros((N, m.nmocap, 3)); mocap_q = np.zeros((N, m.nmocap, 4)); mocap_q[..., 0] = 1
    hand = m.body("hand").mocapid[0] if hasattr(m.body("hand"), "mocapid") else m.body_mocapid[m.body("hand").id]
    eq_active = np.zeros((N, m.neq), bool)
    xfrc = np.zeros((N, m.nbody, 6))
    pen_max = np.zeros(N); ovf = np.zeros(N, int); nan = np.zeros(N, bool)
    steps = int(round(budget_s / dt / decim))
    for it in range(steps):
        t = it * decim * dt
        st = S.read(be, ("xpos", "xquat", "xmat", "cvel", "site_xpos"))
        active = slot < 4
        j = order[np.minimum(slot, 3)]
        el = t - t0
        xfrc[:] = 0
        # --- grab: put the hand on the leg, weld on
        g = active & (phase == GRAB)
        if g.any():
            grab_p[g] = st["xpos"][w[g], ids.leg[j[g]]]; grab_q[g] = st["xquat"][w[g], ids.leg[j[g]]]
            eq_active[g] = False
            eq_active[w[g], ids.hand_eq[j[g]]] = True
            t_start[w[g], j[g]] = t
            phase[g] = LIFT; t0[g] = t; el[g] = 0
        # --- carried phases: hand pose
        lift_top = grab_p.copy(); lift_top[:, 2] = Z_CARRY
        pos = mocap_p[:, hand].copy(); quat = mocap_q[:, hand].copy()
        sel = active & (phase == LIFT)
        s = smooth(el / PHASE_S[LIFT]); pos[sel] = (grab_p + (lift_top - grab_p) * s[:, None])[sel]; quat[sel] = grab_q[sel]
        sel = active & (phase == MOVE)
        s = smooth(el / PHASE_S[MOVE])
        pos[sel] = (lift_top + (pre_p[w, j] - lift_top) * s[:, None])[sel]
        quat[sel] = slerp(grab_q, mouth_q[w, j], s)[sel]
        sel = active & (phase == DESCEND)
        s = smooth(el / PHASE_S[DESCEND])
        pos[sel] = (pre_p[w, j] + (mouth_p[w, j] - pre_p[w, j]) * s[:, None])[sel]; quat[sel] = mouth_q[w, j][sel]
        mocap_p[:, hand] = pos; mocap_q[:, hand] = quat
        done = {ph: active & (phase == ph) & (el >= PHASE_S[ph]) for ph in (LIFT, MOVE, DESCEND)}   # before any update
        for ph, dn in done.items():
            phase[dn] = ph + 1; t0[dn] = t
            if ph == DESCEND:
                eq_active[dn] = False
        # --- screw
        k = j                                   # leg j goes into socket j
        dep = S.depth(st, ids, k, j)
        sc = active & (phase == SCREW)
        if sc.any():
            z = S.socket_axis(st, ids, k)
            spin = S.rel_spin(st, ids, k, j)
            tau = S.torque_push_law(spin)
            drive = sc & (dep < S.SEAT - 0.0003)
            xfrc[w[drive], ids.leg[j[drive]], 0:3] = push * z[drive]
            xfrc[w[drive], ids.leg[j[drive]], 3:6] = tau[drive, None] * z[drive]
            v_ax = (st["cvel"][w, ids.leg[j], 3:6] * z).sum(-1)       # com linear velocity along the axis
            work[w[drive], j[drive]] += (np.abs(tau * spin) + np.abs(push * v_ax))[drive] * decim * dt
            seated_now = sc & (dep >= S.SEAT - 0.0003)
            bad = sc & ((t - t0 >= SCREW_TIMEOUT_S) | (dep < FELL_OUT) | ~np.isfinite(dep))
            to_settle = seated_now | bad
            why = np.where(~np.isfinite(dep), 2, np.where(dep < FELL_OUT, 1, 0))
            status[w[bad], j[bad]] = FAILED; t_end[w[bad], j[bad]] = t; reason[w[bad], j[bad]] = why[bad]
            phase[to_settle] = SETTLE; t0[to_settle] = t
        # --- settle and judge
        se = active & (phase == SETTLE) & (t - t0 >= SETTLE_S)
        if se.any():
            ok = se & (dep > S.SEAT - S.SEATED_TOL) & (status[w, j] == UNTRIED)
            status[w[ok], j[ok]] = COMPLETED; t_end[w[ok], j[ok]] = t
            fail = se & ~ok & (status[w, j] == UNTRIED)
            status[w[fail], j[fail]] = FAILED; t_end[w[fail], j[fail]] = t; reason[w[fail], j[fail]] = 3
            slot[se] += 1; phase[se] = GRAB; t0[se] = t
        be.set("mocap_pos", mocap_p); be.set("mocap_quat", mocap_q)
        be.set("eq_active", eq_active); be.set("xfrc_applied", xfrc)
        be.step(decim)
        cs = be.contact_stats(clear=True)
        pen_max = np.maximum(pen_max, np.where(np.isfinite(cs["min_dist_mask"]), -cs["min_dist_mask"], 0) * 1000)
        ovf += cs["overflow_steps"]
        if it % 20 == 0:
            nan |= ~np.isfinite(be.get("qpos")).all(-1)
        if (slot >= 4).all():
            break
    t_final = (it + 1) * decim * dt
    # budget ran out: the leg in progress and the ones after it are unfinished
    for n in range(N):
        for jj in order[slot[n]:]:
            if status[n, jj] == UNTRIED:
                status[n, jj] = UNFINISHED
    st = S.read(be, ("xpos", "xmat", "site_xpos"))
    final_dep = np.stack([S.depth(st, ids, np.full(N, jj), np.full(N, jj)) for jj in range(4)], 1)
    undone = (status == COMPLETED) & ~(final_dep > S.SEAT - S.SEATED_TOL)
    nan |= ~np.isfinite(be.get("qpos")).all(-1)
    chain_ok = (status == COMPLETED).all(1) & ~undone.any(1) & ~nan
    p_leg = float((status == COMPLETED).sum() / (4 * N))
    t_chain = np.array([t_end[n].max() if chain_ok[n] else np.nan for n in range(N)])
    return dict(
        nworld=N, legs=4 * N,
        chain_success_rate=float(chain_ok.mean()), chain_success=f"{int(chain_ok.sum())}/{N}",
        completed=int((status == COMPLETED).sum()), failed=int((status == FAILED).sum()),
        unfinished=int((status == UNFINISHED).sum()), undone=int(undone.sum()),
        failed_by_reason={r: int((reason == i).sum()) for i, r in enumerate(REASONS)},
        leg_success_rate=p_leg, leg_success_rate_pow4=p_leg ** 4,
        leg_success_by_slot=[float((status[:, jj] == COMPLETED).mean()) for jj in order],
        chain_time_s_median=float(np.nanmedian(t_chain)) if chain_ok.any() else float("nan"),
        leg_time_s_median=float(np.nanmedian(t_end - t_start)) if np.isfinite(t_end - t_start).any() else float("nan"),
        screw_work_J_per_leg_median=float(np.median(work[status == COMPLETED])) if (status == COMPLETED).any() else float("nan"),
        screw_work_J_per_chain_median=float(np.median(work[chain_ok].sum(1))) if chain_ok.any() else float("nan"),
        legs_per_sim_hour=float((status == COMPLETED).sum() / N / t_final * 3600),
        max_thread_penetration_mm=float(pen_max.max()), overflow_steps=int(ovf.sum()), nan_worlds=int(nan.sum()),
        sim_s=t_final, params=dict(order=order.tolist(), budget_s=budget_s, seed=seed, push_N=push,
                                    screw_timeout_s=SCREW_TIMEOUT_S, settle_s=SETTLE_S, phase_s={str(k): v for k, v in PHASE_S.items()},
                                    z_carry=Z_CARRY, dt=dt, control_every_steps=decim),
        per_world_status=status.tolist() if N <= 16 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu", choices=["cpu", "mjwarp", "newton"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", type=int, default=1)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", default="0,1,2,3")
    a = ap.parse_args()
    m = S.build(hand=True)
    be = B.make(a.backend, m, a.nworld, S.thread_mask(m), a.device)
    r = run(be, tuple(int(x) for x in a.order.split(",")), a.budget, a.seed)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
