"""OmniReset-style reset banks for the G1 + Sharpa + UTTER scene (MuJoCo CPU, convex threads, dt 1 ms).

Banks (OmniReset names in brackets; see papers/omnireset-notes.md and plan section 3.6):

  reaching          [ObjectAnywhereEEAnywhere]  top + 4 legs resting at random poses, waist/arms/fingers random
  near_object       [ObjectRestingEEGrasped]    a leg resting on the table, hand at a bank grasp + small offset,
                                                fingers anywhere between pre-shape and grasp
  grasped           [ObjectAnywhereEEGrasped]   a leg held in the air, random 6D pose in the workspace
  near_goal         [ObjectPartiallyAssembledEEGrasped]  leg on the helix in a socket of the upside-down top, held:
                                                60 %: tip depth U(0, 21.5 mm), yaw at the thread phase +- 5 deg
                                                40 %: mouth perturbations (W1): depth U(-3, 5 mm), lateral <= 3 mm,
                                                      tilt <= 4 deg, any yaw
  regrasp           (new) leg partly screwed (depth U(3, 21.5 mm), on the helix), hand open 1-4 cm off a grasp
  support_hand      (new) a near_goal state for the right hand + the left palm pressing down on the top's rim
  assembly_progress (new) 0-3 other legs seated, the rest lying on the table, top yaw random, and the next leg in
                    one of near_object / grasped / near_goal / regrasp
  two_hand_A..F     (new) one hand holds the top, the other turns a leg on the helix; phase A-E = position in the
                    turning hand's stroke, F = leg held above the socket (fad_sim/gen/two_hand.py)

Every candidate goes through the same validation:
  1. IK (fad_sim.gen.ik) for the hand targets; reject if the hand base misses by > 4 mm / 0.05 rad.
  2. Collision check after mj_forward: reject any non-thread contact deeper than 1.5 mm, any thread-thread
     contact deeper than 0.5 mm (overlapping ridges), and any robot contact with the floor.
  3. Settle with the robot held at its pose (actuator targets with a static gravity offset): 100 steps, then
     100 more steps over which nothing may drift. Resting parts (top, resting legs) < 3 mm / 3 deg; a held leg
     < 5 mm / 5 deg relative to the hand; a leg in a socket < 1.5 mm of depth change; no NaN.
  The state after step 3 is what is stored (qpos, qvel, ctrl), plus a simulator-neutral copy: world poses of
  top and legs and the actuated joints by name.

    python -m fad_sim.gen.banks --bank near_goal --n 1000 --workers 4 --out runs/reset/near_goal.npz
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import mujoco
import numpy as np

from . import ik
from .scene import (DT, P, PITCH, ROOT, SEAT_DEPTH, TABLE_H, Scene, axis_angle_quat, mat_from_quat, quat_from_mat,
                    quat_mul, random_quat)

BANKS = ("reaching", "near_object", "grasped", "near_goal", "regrasp", "support_hand", "assembly_progress")
TWO_HAND_BANKS = tuple(f"two_hand_{p}" for p in "ABCDEF")   # fad_sim/gen/two_hand.py
GRASP_DIR = os.environ.get("FAD_GRASP_DIR", os.path.join(ROOT, "runs", "reset"))
Q_FLIP = np.array([0.0, 1.0, 0.0, 0.0])          # 180 deg about x: top upside down
LEGS = ("leg0", "leg1", "leg2", "leg3")
SEATED = SEAT_DEPTH - 0.0003                     # stored depth of an already-seated leg
PALM = np.array([0.025, 0.0, 0.045])             # palm surface centre in the C_MC frame (palm geom max x = 0.025)

# validation thresholds
TABLE_X_NEAR = 0.22                               # near edge of the work table (g1_utter/robot.py)
PEN_MAX = 0.0015
PEN_THREAD = 0.0005
REST_TOL = (0.003, 3.0)
HELD_TOL = (0.005, 5.0)
DEPTH_TOL = 0.0015


def _rot_deg(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


class Generator:
    def __init__(self, seed=0):
        self.sc = Scene()
        self.m, self.d = self.sc.m, self.sc.d
        self.rng = np.random.default_rng(seed)
        self.grasps = {}
        for s in ("right", "left"):
            f = os.path.join(GRASP_DIR, f"grasps_leg_{s}.npz")
            if os.path.exists(f):
                g = dict(np.load(f))
                names = [str(n) for n in g["joint_names"]]
                order = [names.index(self.m.joint(j).name) for j in self.sc.hand_joints[s]]
                for k in ("q_grasp", "q_pre", "q_squeeze"):
                    g[k] = g[k][:, order]
                self.grasps[s] = g
        self.floor_geom = self.m.geom("floor").id
        self.table_body = self.m.body("work_table").id
        self.stats = {}

    # ---- layout -----------------------------------------------------------------------------------
    def top_pose(self, x=(0.45, 0.70), y=(-0.15, 0.35), yaw=(-math.pi, math.pi)):
        """Upside-down top resting on the work table, fully on it (near edge at x = 0.22)."""
        r = self.rng
        for _ in range(100):
            q = quat_mul(axis_angle_quat([0, 0, 1], r.uniform(*yaw)), Q_FLIP)
            p = np.array([r.uniform(*x), r.uniform(*y), TABLE_H + 0.0005])
            R = mat_from_quat(q)
            c = np.array([p + R @ np.array([sx * P["L"] / 2, sy * P["W"] / 2, 0]) for sx in (-1, 1) for sy in (-1, 1)])
            if c[:, 0].min() > TABLE_X_NEAR + 0.01 and np.abs(c[:, 1]).max() < 0.68:
                return p, q
        return p, q

    def lying_leg_pose(self, x=(0.27, 1.05), y=(-0.65, 0.65)):
        r = self.rng
        th = r.uniform(-math.pi, math.pi)
        z = np.array([math.cos(th), math.sin(th), 0.0])
        xa = np.array([0, 0, 1.0])
        R = np.c_[xa, np.cross(z, xa), z]
        R = R @ mat_from_quat(axis_angle_quat([0, 0, 1], r.uniform(-math.pi, math.pi)))
        mid = np.array([r.uniform(*x), r.uniform(*y), TABLE_H + P["collar_r"] + 0.001])
        return mid - R @ np.array([0, 0, P["leg_len"] / 2]), quat_from_mat(R)

    def layout(self, q, legs_lying, top=None, target_leg_region=None):
        """Place the top and the lying legs without overlaps (rejection on penetration). Returns ok."""
        sc = self.sc
        tp, tq = top if top is not None else self.top_pose()
        sc.set_free(q, "top", tp, tq)
        for leg in legs_lying:
            for _ in range(30):
                kw = target_leg_region if (target_leg_region and leg == target_leg_region[0]) else {}
                lp, lq = self.lying_leg_pose(**(kw[1] if kw else {}))
                sc.set_free(q, leg, lp, lq)
                if self._object_overlap(q, leg) > -0.001:
                    break
            else:
                return False
        return True

    def _object_overlap(self, q, leg):
        """Deepest contact between `leg` and the other parts / table (robot ignored)."""
        m, d, sc = self.m, self.d, self.sc
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        b = sc.body[leg]
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b in (b1, b2) and not ({b1, b2} & sc.robot_bodies) and {b1, b2} != {b, self.table_body}:
                worst = min(worst, c.dist)
        return worst

    # ---- robot ------------------------------------------------------------------------------------
    def random_arms(self, q, sides=("left", "right"), spread=0.6, waist=True):
        sc, m, r = self.sc, self.m, self.rng
        js = (list(sc.waist_joints) if waist else []) + sum([sc.arm_joints[s] for s in sides], [])
        a = m.jnt_qposadr[js]
        lo, hi = m.jnt_range[js, 0], m.jnt_range[js, 1]
        q[a] = np.clip(sc.q_home[a] + r.uniform(-spread, spread, len(a)) * (hi - lo) / 2, lo, hi)

    def random_fingers(self, q, side, closed=None):
        sc, m, r = self.sc, self.m, self.rng
        js = sc.hand_joints[side]
        lo, hi = m.jnt_range[js, 0], m.jnt_range[js, 1]
        c = r.uniform(0, 0.6) if closed is None else closed
        q[m.jnt_qposadr[js]] = np.clip(lo + (c + r.uniform(-0.1, 0.1, len(js))) * (hi - lo), lo, hi)

    def grasp_target(self, side, leg_pos, leg_quat, gi):
        g = self.grasps[side]
        R = mat_from_quat(leg_quat)
        return leg_pos + R @ g["hand_pos"][gi], quat_mul(leg_quat, g["hand_quat"][gi])

    def pick_grasp(self, side, lp, lq, z_min, palm_down=None, tries=64):
        """A random bank grasp whose hand base is above z_min and, for a part lying on the table, whose palm
        faces down (palm normal z < -palm_down). Fingertips reach ~0.17 m along the hand z axis, so the hand z axis
        must not point into the table either."""
        r = self.rng
        n = len(self.grasps[side]["hand_pos"])
        for _ in range(tries):
            gi = int(r.integers(n))
            hp, hq = self.grasp_target(side, lp, lq, gi)
            R = mat_from_quat(hq)
            if hp[2] < z_min:
                continue
            f = R[:, 2]                      # finger direction: not back toward the robot, not across the body
            if f[0] < -0.3 or (f[1] > 0.6 if side == "right" else f[1] < -0.6):
                continue
            if palm_down is not None and (R[2, 0] > -palm_down or (hp + R @ np.array([0.03, 0, 0.16]))[2] < TABLE_H + 0.01):
                continue
            return gi, hp, hq
        return None, None, None

    def set_grasp_fingers(self, q, side, gi, mix=1.0):
        """Fingers at the grasp (mix=1) or between pre-shape (0) and grasp. Returns squeeze ctrl for the hand."""
        g = self.grasps[side]
        a = self.m.jnt_qposadr[self.sc.hand_joints[side]]
        q[a] = (1 - mix) * g["q_pre"][gi] + mix * g["q_grasp"][gi]
        return g["q_squeeze"][gi] if mix >= 1.0 else q[a].copy()

    def solve_ik(self, q, targets):
        q2, ok, pe, re = ik.solve(self.sc, q, targets, rng=self.rng)
        # reject contorted solutions (waist far over, arm joints on their limits) even if the hand target is met
        return q2, ok and ik.natural(self.sc, q2, tuple(targets))

    # ---- validation -------------------------------------------------------------------------------
    def collision_ok(self, q):
        m, d, sc = self.m, self.d, self.sc
        d.qpos[:] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            thread = sc.thread_geoms[c.geom1] and sc.thread_geoms[c.geom2]
            if c.dist < -(PEN_THREAD if thread else PEN_MAX):
                return False, "penetration_thread" if thread else "penetration"
            if self.floor_geom in (c.geom1, c.geom2) and ({b1, b2} & sc.robot_bodies):
                return False, "robot_floor"
        return True, ""

    def poses(self):
        d, sc = self.d, self.sc
        return {n: (d.xpos[sc.body[n]].copy(), d.xmat[sc.body[n]].reshape(3, 3).copy())
                for n in ("top",) + LEGS + ("left_hand_C_MC", "right_hand_C_MC")}

    def depth_of(self, leg, k):
        d, sc = self.d, self.sc
        tp, tq = d.xpos[sc.body["top"]], quat_from_mat(d.xmat[sc.body["top"]].reshape(3, 3))
        sp, sq = sc.socket_world(tp, tq, k)
        tip = d.xpos[sc.body[leg]] + d.xmat[sc.body[leg]].reshape(3, 3)[:, 2] * (P["leg_len"] + P["collar_t"] + P["stub_len"])
        return float((tip - sp) @ mat_from_quat(sq)[:, 2])

    def settle(self, q, ctrl, roles):
        """roles: {body: ("rest",) | ("held", side) | ("socket", k)}. Returns (ok, reason)."""
        m, d = self.m, self.d
        d.qpos[:] = q
        d.qvel[:] = 0
        d.ctrl[:] = ctrl
        d.xfrc_applied[:] = 0
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            return False, "nan"
        p0 = self.poses()
        dep0 = {b: self.depth_of(b, r[1]) for b, r in roles.items() if r[0] == "socket"}
        for _ in range(100):
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            return False, "nan"
        p1 = self.poses()
        for b, r in roles.items():
            if r[0] == "touch":           # e.g. the support palm must be on the top
                hand = {x for x in self.sc.robot_bodies if self.m.body(x).name.startswith(r[1])}
                tb = self.sc.body[r[2]]
                if not any({self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]} & hand and
                           tb in (self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]) for c in d.contact[:d.ncon]):
                    return False, "no_support_contact"
                continue
            if r[0] == "rest":
                if np.linalg.norm(p1[b][0] - p0[b][0]) > REST_TOL[0] or _rot_deg(p0[b][1], p1[b][1]) > REST_TOL[1]:
                    return False, f"drift_{'top' if b == 'top' else 'leg'}"
            elif r[0] == "held":
                h = f"{r[1]}_hand_C_MC"
                rel0 = p0[h][1].T @ (p0[b][0] - p0[h][0]), p0[h][1].T @ p0[b][1]
                rel1 = p1[h][1].T @ (p1[b][0] - p1[h][0]), p1[h][1].T @ p1[b][1]
                if np.linalg.norm(rel1[0] - rel0[0]) > HELD_TOL[0] or _rot_deg(rel0[1], rel1[1]) > HELD_TOL[1]:
                    return False, "slip"
            elif r[0] == "socket":
                if abs(self.depth_of(b, r[1]) - dep0[b]) > DEPTH_TOL:
                    return False, "depth_drift"
                if r[1] is not None and len(r) > 2 and r[2] == "free":   # standing alone: must not tip
                    if _rot_deg(p0[b][1], p1[b][1]) > REST_TOL[1]:
                        return False, "tip_over"
        # robot must not be driven far from its targets (e.g. an arm pinned in a collision)
        err = np.abs(d.qpos[self.sc.act_qadr] - d.ctrl)
        if np.max(err) > 0.5:
            return False, "robot_blocked"
        return True, ""

    # ---- bank samplers ----------------------------------------------------------------------------
    # each returns (q, ctrl, roles, meta) or (None, reason)
    def _side(self, p_right=0.75):
        return "right" if (self.rng.random() < p_right or "left" not in self.grasps) else "left"

    # hand base frame (C_MC): +z along the fingers, +x palm normal. Nominal reach pose: fingers forward, palm down.
    R_REACH = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])

    def reach_target(self, side):
        """A hand pose in front of the robot: position in a workspace box over the table, orientation the
        nominal reach pose turned by up to ~50 deg about a random axis (OmniReset samples end-effector poses
        and solves IK; it does not sample joints)."""
        r = self.rng
        y = (-0.45, 0.05) if side == "right" else (-0.05, 0.45)
        pos = np.array([r.uniform(0.15, 0.50), r.uniform(*y), r.uniform(TABLE_H + 0.10, TABLE_H + 0.45)])
        ang = np.deg2rad(50.0) * r.random() ** 0.5
        quat = quat_mul(axis_angle_quat(r.normal(size=3), ang), quat_from_mat(self.R_REACH))
        return pos, quat

    def s_reaching(self):
        sc, q = self.sc, self.sc.q_home.copy()
        if not self.layout(q, LEGS):
            return None, "layout"
        q, ok = self.solve_ik(q, {s: self.reach_target(s) for s in ("left", "right")})
        if not ok:
            return None, "ik"
        for s in ("left", "right"):
            self.random_fingers(q, s)
        ctrl = sc.hold_ctrl(q)
        return (q, ctrl, {b: ("rest",) for b in ("top",) + LEGS}, dict(leg=-1, socket=-1, side="")), ""

    def s_near_object(self, q=None, leg=None, extra_roles=None):
        sc, r = self.sc, self.rng
        side = self._side()
        leg = leg or LEGS[r.integers(4)]
        if q is None:
            q = sc.q_home.copy()
            region = dict(x=(0.25, 0.50), y=(-0.50, 0.0)) if side == "right" else dict(x=(0.25, 0.50), y=(0.0, 0.50))
            if not self.layout(q, LEGS, target_leg_region=(leg, region)):
                return None, "layout"
        lp, lq = sc.get_free(q, leg)
        gi, hp, hq = self.pick_grasp(side, lp, lq, z_min=TABLE_H + 0.03, palm_down=0.3)
        if gi is None:
            return None, "no_grasp_from_above"
        # small offset: back off along the palm normal, then jitter
        Rh = mat_from_quat(hq)
        # a resting leg touches the table, so a full wrap cannot be in place: the hand hovers 1.5-5 cm off the
        # grasp along the palm normal with the fingers between pre-shape and 70 % closed (collision check decides)
        hp = hp - Rh[:, 0] * r.uniform(0.015, 0.05) + r.normal(0, 0.007, 3)
        hq = quat_mul(hq, axis_angle_quat(r.normal(size=3), r.normal(0, 0.12)))
        mix = r.uniform(0, 0.7)
        hand_ctrl = self.set_grasp_fingers(q, side, gi, mix)
        q, ok = self.solve_ik(q, {side: (hp, hq)})
        if not ok:
            return None, "ik"
        ctrl = sc.hold_ctrl(q, {side: hand_ctrl})
        roles = {b: ("rest",) for b in ("top",) + LEGS}
        roles.update(extra_roles or {})
        roles[leg] = ("rest",)
        return (q, ctrl, roles, dict(leg=int(leg[-1]), socket=-1, side=side, grasp=int(gi), closed=float(mix))), ""

    def s_grasped(self, q=None, leg=None, extra_roles=None):
        sc, r = self.sc, self.rng
        side = self._side()
        leg = leg or LEGS[r.integers(4)]
        if q is None:
            q = sc.q_home.copy()
            if not self.layout(q, [x for x in LEGS if x != leg]):
                return None, "layout"
        gi = r.integers(len(self.grasps[side]["hand_pos"]))
        g = self.grasps[side]
        # hand pose in the workspace (OmniReset: object anywhere in the air), leg follows from the grasp
        ys = -1 if side == "right" else 1
        hp = np.array([r.uniform(0.15, 0.50), ys * r.uniform(0.05, 0.45), TABLE_H + r.uniform(0.08, 0.45)])
        hq = random_quat(r)
        Rh = mat_from_quat(hq)
        Rg = mat_from_quat(g["hand_quat"][gi])
        RL = Rh @ Rg.T
        lp = hp - RL @ g["hand_pos"][gi]
        sc.set_free(q, leg, lp, quat_from_mat(RL))
        hand_ctrl = self.set_grasp_fingers(q, side, gi, 1.0)
        q, ok = self.solve_ik(q, {side: (hp, hq)})
        if not ok:
            return None, "ik"
        ctrl = sc.hold_ctrl(q, {side: hand_ctrl})
        roles = {b: ("rest",) for b in ("top",) + LEGS if b != leg}
        roles.update(extra_roles or {})
        roles[leg] = ("held", side)
        return (q, ctrl, roles, dict(leg=int(leg[-1]), socket=-1, side=side, grasp=int(gi))), ""

    def _leg_on_helix(self, q, leg, k, mode):
        sc, r = self.sc, self.rng
        tp, tq = sc.get_free(q, "top")
        if mode == "helix":
            depth = r.uniform(0.0, SEATED)
            yaw = sc.thread_yaw(depth) + math.radians(r.uniform(-5, 5))
            lat, tilt = (0.0, 0.0), (0.0, 0.0)
        elif mode == "regrasp":
            depth = r.uniform(0.003, SEATED)
            yaw = sc.thread_yaw(depth) + math.radians(r.uniform(-5, 5))
            lat, tilt = (0.0, 0.0), (0.0, 0.0)
        else:   # mouth perturbation (W1 jam states)
            depth = r.uniform(-0.003, 0.005)
            yaw = r.uniform(0, 2 * math.pi)
            a = r.uniform(0, 2 * math.pi)
            lat = tuple(r.uniform(0, 0.003) * np.array([math.cos(a), math.sin(a)]))
            b = r.uniform(0, 2 * math.pi)
            tilt = tuple(math.radians(r.uniform(0, 4)) * np.array([math.cos(b), math.sin(b)]))
        lp, lq = sc.leg_in_socket(tp, tq, k, depth, yaw, lat, tilt)
        sc.set_free(q, leg, lp, lq)
        return dict(depth=float(depth), yaw=float(yaw % (2 * math.pi)), lateral=float(np.hypot(*lat)),
                    tilt=float(math.degrees(np.hypot(*tilt))), mode=mode)

    def near_socket(self, q, side, p_near=0.7):
        """Socket index: with p_near the socket closest to the working hand's side, else any."""
        sc, r = self.sc, self.rng
        if r.random() > p_near:
            return int(r.integers(4))
        tp, tq = sc.get_free(q, "top")
        ref = np.array([0.25, -0.2 if side == "right" else 0.2])
        dist = [np.linalg.norm(sc.socket_world(tp, tq, k)[0][:2] - ref) for k in range(4)]
        return int(np.argmin(dist))

    def s_near_goal(self, q=None, leg=None, k=None, extra_roles=None, side=None, mode=None):
        sc, r = self.sc, self.rng
        side = side or self._side()
        leg = leg or LEGS[r.integers(4)]
        if q is None:
            q = sc.q_home.copy()
            if not self.layout(q, [x for x in LEGS if x != leg]):
                return None, "layout"
        k = self.near_socket(q, side) if k is None else k
        mode = mode or ("helix" if r.random() < 0.6 else "mouth")
        info = self._leg_on_helix(q, leg, k, mode)
        lp, lq = sc.get_free(q, leg)
        if self._object_overlap(q, leg) < -PEN_MAX:
            return None, "leg_overlap"
        # grasps whose hand stays out of the top: try a few
        gi, hp, hq = self.pick_grasp(side, lp, lq, z_min=TABLE_H + 0.06)
        if gi is None:
            return None, "grasp_low"
        hand_ctrl = self.set_grasp_fingers(q, side, gi, 1.0)
        q, ok = self.solve_ik(q, {side: (hp, hq)})
        if not ok:
            return None, "ik"
        ctrl = sc.hold_ctrl(q, {side: hand_ctrl})
        roles = {b: ("rest",) for b in ("top",) + LEGS if b != leg}
        roles.update(extra_roles or {})
        roles[leg] = ("held", side)
        return (q, ctrl, roles, dict(leg=int(leg[-1]), socket=k, side=side, grasp=int(gi), **info)), ""

    def s_regrasp(self, q=None, leg=None, k=None, extra_roles=None):
        sc, r = self.sc, self.rng
        side = self._side()
        leg = leg or LEGS[r.integers(4)]
        if q is None:
            q = sc.q_home.copy()
            if not self.layout(q, [x for x in LEGS if x != leg]):
                return None, "layout"
        k = self.near_socket(q, side) if k is None else k
        info = self._leg_on_helix(q, leg, k, "regrasp")
        lp, lq = sc.get_free(q, leg)
        gi, hp, hq = self.pick_grasp(side, lp, lq, z_min=TABLE_H + 0.06)
        if gi is None:
            return None, "grasp_low"
        Rh = mat_from_quat(hq)
        hp = hp - Rh[:, 0] * r.uniform(0.01, 0.04) + r.normal(0, 0.005, 3)   # open hand, backed off the leg
        hq = quat_mul(hq, axis_angle_quat(r.normal(size=3), r.normal(0, 0.15)))
        hand_ctrl = self.set_grasp_fingers(q, side, gi, r.uniform(0, 0.4))
        q, ok = self.solve_ik(q, {side: (hp, hq)})
        if not ok:
            return None, "ik"
        ctrl = sc.hold_ctrl(q, {side: hand_ctrl})
        roles = {b: ("rest",) for b in ("top",) + LEGS if b != leg}
        roles.update(extra_roles or {})
        roles[leg] = ("socket", k, "free")
        return (q, ctrl, roles, dict(leg=int(leg[-1]), socket=k, side=side, grasp=int(gi), **info)), ""

    def support_target(self, q):
        """Left palm pressing down on a point of the top's rim (the rim edge nearest the robot side)."""
        sc, r = self.sc, self.rng
        tp, tq = sc.get_free(q, "top")
        Rt = mat_from_quat(tq)
        hx, hy = P["L"] / 2 - P["rim_t"] / 2, P["W"] / 2 - P["rim_t"] / 2
        z_rim = -(P["plate_t"] + P["rim_h"])           # rim edge in the top frame (top upside down: up in world)
        cands = [np.array([s * hx, u, z_rim]) for s in (-1, 1) for u in np.linspace(-hy + 0.04, hy - 0.04, 5)]
        cands += [np.array([u, s * hy, z_rim]) for s in (-1, 1) for u in np.linspace(-hx + 0.05, hx - 0.05, 7)]
        W = [tp + Rt @ c for c in cands]
        # left hand: prefer points with y > -0.05 and near the robot (small x)
        score = [w[0] + 0.5 * max(0.0, -0.05 - w[1]) + r.uniform(0, 0.08) for w in W]
        i = int(np.argmin(score))
        pt, along = W[i], Rt @ (np.array([0, 1.0, 0]) if abs(cands[i][0]) > hx - 0.01 else np.array([1.0, 0, 0]))
        x_h = np.array([0, 0, -1.0])                        # palm normal down
        zf = along - (along @ x_h) * x_h
        zf /= np.linalg.norm(zf)
        if zf[0] < 0:                                       # fingers pointing away from the robot
            zf = -zf
        th = r.uniform(-0.5, 0.5)
        zf = math.cos(th) * zf + math.sin(th) * np.cross(x_h, zf)
        R = np.c_[x_h, np.cross(zf, x_h), zf]
        press = r.uniform(0.0, 0.0012)            # into the rim; the collision check allows 1.5 mm
        hp = pt + np.array([0, 0, P["rim_t"] * 0]) - R @ PALM + np.array([0, 0, -press])
        return hp, quat_from_mat(R)

    def s_support_hand(self):
        sc, r = self.sc, self.rng
        out, why = self.s_near_goal(side="right")
        if out is None:
            return None, why
        q, ctrl, roles, meta = out
        hp, hq = self.support_target(q)
        self.random_fingers(q, "left", closed=r.uniform(0.0, 0.3))
        q, ok = self.solve_ik(q, {"right": self._hand_pose_now(q, "right"), "left": (hp, hq)})
        if not ok:
            return None, "ik_support"
        hand_ctrl = {"right": ctrl[sc.hand_act["right"]]}
        ctrl = sc.hold_ctrl(q, hand_ctrl)
        roles = dict(roles, support=("touch", "left", "top"))
        meta.update(support="rim_press")
        return (q, ctrl, roles, meta), ""

    def _hand_pose_now(self, q, side):
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        b = self.sc.body[f"{side}_hand_C_MC"]
        return d.xpos[b].copy(), quat_from_mat(d.xmat[b].reshape(3, 3))

    def s_assembly_progress(self):
        sc, r = self.sc, self.rng
        n_seated = int(r.integers(0, 4))
        socks = list(r.permutation(4))
        legs = list(r.permutation(LEGS))
        q = sc.q_home.copy()
        tp, tq = self.top_pose()
        sc.set_free(q, "top", tp, tq)
        roles = {}
        for i in range(n_seated):
            leg, k = legs[i], int(socks[i])
            depth = SEATED
            lp, lq = sc.leg_in_socket(tp, tq, k, depth, sc.thread_yaw(depth))
            sc.set_free(q, leg, lp, lq)
            roles[leg] = ("socket", k)
        nxt, k = legs[n_seated], int(socks[n_seated])
        lying = legs[n_seated:] if True else []
        if not self.layout(q, lying, top=(tp, tq)):
            return None, "layout"
        kind = ["near_object", "grasped", "near_goal", "regrasp"][r.integers(4)]
        if kind == "near_object":
            out, why = self.s_near_object(q=q, leg=nxt, extra_roles=roles)
        elif kind == "grasped":
            out, why = self.s_grasped(q=q, leg=nxt, extra_roles=roles)
        elif kind == "near_goal":
            out, why = self.s_near_goal(q=q, leg=nxt, k=k, extra_roles=roles)
        else:
            out, why = self.s_regrasp(q=q, leg=nxt, k=k, extra_roles=roles)
        if out is None:
            return None, why
        q, ctrl, rl, meta = out
        meta.update(n_seated=n_seated, kind=kind, seated_sockets=[int(s) for s in socks[:n_seated]],
                    seated_legs=[int(l[-1]) for l in legs[:n_seated]])
        if kind in ("near_object", "grasped"):
            meta["socket"] = k
        return (q, ctrl, rl, meta), ""

    # ---- driver -----------------------------------------------------------------------------------
    def one(self, bank):
        out, why = getattr(self, f"s_{bank}")()
        if out is None:
            return None, why
        q, ctrl, roles, meta = out
        ok, why = self.collision_ok(q)
        if not ok:
            return None, why
        ok, why = self.settle(q, ctrl, roles)
        if not ok:
            return None, why
        d = self.d
        meta = dict(meta, roles={k: list(v) for k, v in roles.items()})
        return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=ctrl.copy(), meta=meta), "ok"


def _worker(args):
    bank, n, seed, max_tries, tlimit = args
    if bank.startswith("two_hand"):
        from .two_hand import TwoHandGenerator
        g = TwoHandGenerator(seed)
    else:
        g = Generator(seed)
    out, reasons, tries, t0 = [], {}, 0, time.time()
    while len(out) < n and tries < max_tries and time.time() - t0 < tlimit:
        tries += 1
        s, why = g.one(bank)
        reasons[why] = reasons.get(why, 0) + 1
        if s is not None:
            out.append(s)
    return out, reasons, tries, time.time() - t0


def build(bank, n, workers=4, seed=0, tlimit=3600.0):
    per = [n // workers + (i < n % workers) for i in range(workers)]
    jobs = [(bank, p, seed * 1000 + i, 5000 * p + 1000, tlimit) for i, p in enumerate(per)]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_worker, jobs)
    states = sum([r[0] for r in res], [])
    reasons = {}
    for r in res:
        for k, v in r[1].items():
            reasons[k] = reasons.get(k, 0) + v
    tries = sum(r[2] for r in res)
    secs = max(r[3] for r in res)
    return states, reasons, tries, secs


def save(path, bank, states, reasons, tries, secs, seed):
    sc = Scene()
    m = sc.m
    q = np.array([s["qpos"] for s in states]) if states else np.zeros((0, m.nq))
    obj = {}
    for nme in ("top",) + LEGS:
        a = sc.free_qadr[nme]
        obj[nme] = q[:, a:a + 7]
    act_names = [m.joint(j).name for j in sc.act_joint]
    np.savez_compressed(
        path,
        bank=bank, qpos=q, qvel=np.array([s["qvel"] for s in states]), ctrl=np.array([s["ctrl"] for s in states]),
        **{f"pose_{k}": v for k, v in obj.items()},
        joint_q=q[:, sc.act_qadr] if len(q) else np.zeros((0, m.nu)), joint_names=np.array(act_names),
        meta=np.array([json.dumps(s["meta"]) for s in states]),
        info=json.dumps(dict(bank=bank, n=len(states), tries=tries, reasons=reasons, seconds=round(secs, 1), seed=seed,
                             scene=os.path.basename(sc.xml), nq=m.nq, dt=DT, pitch=PITCH,
                             pose_format="world pos (3) + quat wxyz (4) of the body frame")),
    )


def merge(paths, out):
    """Concatenate bank chunks (same bank, different seeds) into one file; info sums counts and reasons."""
    zs = [np.load(p) for p in paths]
    infos = [json.loads(str(z["info"])) for z in zs]
    keys = [k for k in zs[0].files if k not in ("bank", "info", "joint_names")]
    reasons = {}
    for i in infos:
        for k, v in i["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    info = dict(infos[0], n=sum(i["n"] for i in infos), tries=sum(i["tries"] for i in infos), reasons=reasons,
                seconds=round(sum(i["seconds"] for i in infos), 1), seed=[i["seed"] for i in infos])
    np.savez_compressed(out, bank=zs[0]["bank"], joint_names=zs[0]["joint_names"], info=json.dumps(info),
                        **{k: np.concatenate([z[k] for z in zs]) for k in keys})
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", nargs="+", help="merge these chunk files into --out and exit")
    ap.add_argument("--bank", choices=BANKS + TWO_HAND_BANKS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tlimit", type=float, default=3600.0, help="wall-time cap per worker [s]")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.merge:
        print(json.dumps(merge(a.merge, a.out)))
        raise SystemExit
    states, reasons, tries, secs = build(a.bank, a.n, a.workers, a.seed, a.tlimit)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save(a.out, a.bank, states, reasons, tries, secs, a.seed)
    print(json.dumps(dict(bank=a.bank, kept=len(states), tries=tries, rate=round(len(states) / max(tries, 1), 3),
                          seconds=round(secs, 1), reasons=reasons)))
