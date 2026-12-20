"""Damped least-squares IK for the fixed-pelvis G1: place hand base bodies (C_MC) at target poses.

Joints used: waist (3) and the arms (7 each). Joint limits are enforced by clamping after each step.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import Scene, mat_from_quat


def _rot_err(R, Rt):
    """Rotation vector taking R to Rt (world frame)."""
    E = Rt @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, E.reshape(9))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def solve(sc: Scene, qpos, targets, iters=80, damping=1e-3, tol_pos=0.004, tol_rot=0.05, rng=None, restarts=3,
          use_waist=True, rot_weight=0.3):
    """targets: {side: (pos, quat)} for the hand base bodies. Returns (qpos, ok, pos_err, rot_err).

    qpos is the seed; only waist and arm joints of the listed sides change.
    """
    m = sc.m
    d = mujoco.MjData(m)
    joints = list(sc.waist_joints) if use_waist else []
    for s in targets:
        joints += sc.arm_joints[s]
    qadr = m.jnt_qposadr[joints]
    dadr = m.jnt_dofadr[joints]
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    best = None
    rng = rng or np.random.default_rng()
    for r in range(restarts):
        q = qpos.copy()
        if r > 0:
            q[qadr] = np.clip(q[qadr] + rng.normal(0, 0.4, len(qadr)), lo, hi)
        for it in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, e = [], []
            perr, rerr = 0.0, 0.0
            for s, (tp, tq) in targets.items():
                b = sc.body[f"{s}_hand_C_MC"]
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jp, jr, b)
                ep = tp - d.xpos[b]
                er = _rot_err(d.xmat[b].reshape(3, 3), mat_from_quat(tq))
                perr = max(perr, np.linalg.norm(ep))
                rerr = max(rerr, np.linalg.norm(er))
                J += [jp[:, dadr], rot_weight * jr[:, dadr]]
                e += [ep, rot_weight * er]
            if perr < tol_pos * 0.25 and rerr < tol_rot * 0.25:
                break
            J = np.vstack(J)
            e = np.concatenate(e)
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(e)), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q[qadr] = np.clip(q[qadr] + dq, lo, hi)
        if best is None or perr + 0.05 * rerr < best[2] + 0.05 * best[3]:
            best = (q.copy(), perr < tol_pos and rerr < tol_rot, perr, rerr)
        if best[1]:
            break
    return best
