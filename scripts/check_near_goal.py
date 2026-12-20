"""Check that near-goal reset states lie on the thread path: screw the leg in from each state.

The robot is moved back to its home pose (hand off the leg) and the leg is driven by the W1 G1-gate hand drive
(fad_sim.thread.screw.HAND: axis held on the socket axis, 1 rev/s, push 2 N), as in
tests/newton/sweep_start_angles.py --ctrl hand. A state counts as seated when the tip reaches stub_len - 1.5 mm
within --seconds. Helix states should seat; mouth-perturbation states are the W1 jam cases, so some may not.

    python scripts/check_near_goal.py runs/reset/v1/near_goal.npz --n 48 --workers 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fad_sim.gen.scene import P, Scene, mat_from_quat, quat_from_mat

HAND = dict(spin=2.0 * math.pi, k_spin=0.05, tau_max=0.3, k_tilt=2.0, c_tilt=0.02, k_lat=200.0, c_lat=2.0)  # screw.HAND
PUSH = 2.0
SEAT_TOL = 0.0015


def run(args):
    path, idx, seconds = args
    z = np.load(path)
    sc = Scene()
    m, d = sc.m, sc.d
    out = []
    for i in idx:
        meta = json.loads(str(z["meta"][i]))
        q = z["qpos"][i].copy()
        q[sc.act_qadr] = sc.q_home[sc.act_qadr]          # robot back home, hand off the leg
        d.qpos[:] = q
        d.qvel[:] = 0
        d.time = 0.0
        d.ctrl[:] = sc.ctrl_home
        mujoco.mj_forward(m, d)
        L = sc.body[f"leg{meta['leg']}"]
        top = sc.body["top"]
        k = meta["socket"]
        tau, depth = 0.0, -1.0
        for step in range(int(seconds / m.opt.timestep)):
            tp, tq = d.xpos[top], quat_from_mat(d.xmat[top].reshape(3, 3))
            sp, sq = sc.socket_world(tp, tq, k)
            zs = mat_from_quat(sq)[:, 2]
            RL = d.xmat[L].reshape(3, 3)
            tip = d.xpos[L] + RL[:, 2] * (P["leg_len"] + P["collar_t"] + P["stub_len"])
            depth = float((tip - sp) @ zs)
            if depth > P["stub_len"] - SEAT_TOL:
                break
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, L, v, 0)
            w, vl = v[:3], v[3:]
            spin = float(w @ zs)
            if step % 5 == 0:
                tau = float(np.clip(HAND["k_spin"] * (HAND["spin"] - spin), -HAND["tau_max"], HAND["tau_max"]))
            f = np.zeros(6)
            f[:3] = PUSH * zs
            f[3:] = tau * zs + HAND["k_tilt"] * np.cross(RL[:, 2], zs) - HAND["c_tilt"] * (w - spin * zs)
            r = d.xipos[L] - sp
            f[:3] += -HAND["k_lat"] * (r - (r @ zs) * zs) - HAND["c_lat"] * (vl - (vl @ zs) * zs)
            d.xfrc_applied[L] = f
            mujoco.mj_step(m, d)
        d.xfrc_applied[:] = 0
        out.append(dict(i=int(i), mode=meta.get("mode"), depth0=meta["depth"], lateral=meta.get("lateral", 0),
                        tilt=meta.get("tilt", 0), final_depth=depth, seated=bool(depth > P["stub_len"] - SEAT_TOL),
                        t=round(d.time, 3)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log")
    a = ap.parse_args()
    z = np.load(a.bank)
    modes = np.array([json.loads(str(s)).get("mode", "") for s in z["meta"]])
    rng = np.random.default_rng(a.seed)
    idx = []
    for mo in ("helix", "mouth"):
        cand = np.where(modes == mo)[0]
        idx += list(rng.choice(cand, size=min(a.n // 2, len(cand)), replace=False))
    chunks = [idx[w::a.workers] for w in range(a.workers)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = sum(pool.map(run, [(a.bank, c, a.seconds) for c in chunks]), [])
    summ = {}
    for mo in ("helix", "mouth"):
        rr = [r for r in res if r["mode"] == mo]
        summ[mo] = dict(seated=sum(r["seated"] for r in rr), n=len(rr))
    print(json.dumps(summ))
    if a.log:
        json.dump(dict(summary=summ, cases=res, bank=a.bank, seconds=a.seconds), open(a.log, "w"), indent=1)
