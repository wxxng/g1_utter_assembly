"""Two-hand reset states for screwing one UTTER leg: one hand holds the top, the other turns the leg.

The UTTER manual puts the top upside down and screws each leg in from above. A person (and the robot) does this
with two hands: one hand keeps the top from turning and sliding, the other turns the leg. OmniReset and the
single-arm banks in banks.py have only one hand, so this module adds:

  holding hand (left)   palm pressing down on the top near the socket: on the rim edge (`rim_press`) or flat on
                        the inside face of the plate (`plate_press`). Present in every state.
  turning hand (right)  a grasp-bank grasp on the leg shaft, the leg on the helix in the socket.
  stance                the socket position in front of the robot and the top yaw are sampled per state. The
                        pelvis is fixed in this model, so this is the same as sampling where the robot stands
                        relative to the furniture; the pelvis-frame socket pose is stored in meta["stance"].
  stroke                for the sampled grasp, how far the hand can turn about the leg axis while holding it:
                        the hand target is rotated about the leg axis in 5 deg steps (and advanced by the thread
                        pitch), each step solved by IK on the turning arm only (waist and holding arm fixed) and
                        checked for collisions. Forward (+, tightening) and backward reach give the stroke
                        interval [-back, +fwd] around the sampled grasp.
  phase                 where in the stroke the state sits (s = 0 at the start of the stroke, 1 at its end):
                          A  just grasped        s in [0.00, 0.15], fingers closed
                          B  mid-turn            s in [0.30, 0.70], fingers closed
                          C  end of wrist range  s in [0.85, 1.00], fingers closed (next: release)
                          D  released, unwinding s anywhere, hand open and backed 1-4 cm off the grasp
                          E  nearly seated       depth within 3 mm of seated, s anywhere, fingers closed
                          F  before insertion    leg held with its tip 3-30 mm above the mouth, lateral <= 5 mm,
                                                 tilt <= 8 deg, any yaw (no stroke measured)
                        A-D sample the tip depth U(0, seated - 3 mm).

Validation is the same as the other banks (collision check, 200-step settle) plus: the top must not drift, and the
holding palm must touch the top after the settle. States whose stroke is under MIN_STROKE are rejected
(`short_stroke`): such a grasp cannot turn the leg without regrasping at once.

    python -m fad_sim.gen.banks --bank two_hand_B --n 20 --workers 2 --out runs/reset/two_hand/two_hand_B.npz
"""
from __future__ import annotations

import math

import numpy as np

from . import ik
from .banks import LEGS, PALM, Q_FLIP, SEATED, TABLE_X_NEAR, Generator
from .scene import P, PITCH, TABLE_H, axis_angle_quat, mat_from_quat, quat_from_mat, quat_mul

PHASES = ("A", "B", "C", "D", "E", "F")
PHASE_S = {"A": (0.0, 0.15), "B": (0.30, 0.70), "C": (0.85, 1.0), "D": (0.0, 1.0), "E": (0.0, 1.0)}
STEP = math.radians(5.0)
MAX_SWEEP = math.radians(270.0)
MIN_STROKE = math.radians(45.0)
HOLD_TRIES, GRASP_TRIES, RELEASE_TRIES = 6, 8, 8
HOLD_TOL = 0.004              # IK position tolerance for the holding palm [m]; the press targets close the gap
PRESS_DEPTH = 0.008          # holding-arm targets: palm this far below the surface (> HOLD_TOL)
NEAR_SEAT = 0.003
F_HEIGHT, F_LATERAL, F_TILT_DEG = (0.003, 0.03), 0.005, 8.0   # phase F: tip above the mouth [m], offsets
TURN, HOLD = "right", "left"
HOLD_X_MAX = 0.54            # holding-palm point x in the pelvis frame [m]: farther fails IK at table height
# stance (world, the work table's near edge is at x = 0.22; feet reach ~0.12 m ahead of the pelvis)
STANCE_X, STANCE_Y, STANCE_YAW = (-0.12, 0.04), (-0.10, 0.10), (-0.35, 0.35)
SOCKET_X, SOCKET_Y = (0.30, 0.48), (-0.22, 0.06)   # socket in the pelvis frame [m]


def apply_stance(m, meta, pelvis0=None):
    """Put the fixed pelvis of model m where a two-hand state was generated (meta["stance"]); without a stance
    in meta, back to pelvis0 = (pos, quat) if given. Call before mj_forward when viewing or loading a state."""
    b = m.body("pelvis").id
    st = meta.get("stance") if isinstance(meta, dict) else None
    if st and "pelvis_pos" in st:
        m.body_pos[b] = st["pelvis_pos"]
        m.body_quat[b] = axis_angle_quat([0, 0, 1], st["pelvis_yaw"])
    elif pelvis0 is not None:
        m.body_pos[b], m.body_quat[b] = pelvis0


class TwoHandGenerator(Generator):
    def __init__(self, seed=0):
        super().__init__(seed)
        self.pelvis = self.m.body("pelvis").id
        self.pelvis0 = (self.m.body_pos[self.pelvis].copy(), self.m.body_quat[self.pelvis].copy())
        self.hold_arm_act = np.array([np.flatnonzero(self.sc.act_joint == j)[0] for j in self.sc.arm_joints[HOLD]])

    # ---- furniture ------------------------------------------------------------------------------
    def set_stance(self):
        """Where the robot stands: pelvis x/y and yaw relative to the fixed work table (pelvis height kept; the legs
        stay at home). The pelvis is a fixed body in this model, so its model pose is changed per sample and stored
        in meta["stance"]; an env that loads the state must place the robot root there."""
        r, m = self.rng, self.m
        pos = np.array([r.uniform(*STANCE_X), r.uniform(*STANCE_Y), self.pelvis0[0][2]])
        yaw = r.uniform(*STANCE_YAW)
        m.body_pos[self.pelvis] = pos
        m.body_quat[self.pelvis] = axis_angle_quat([0, 0, 1], yaw)
        return dict(pelvis_pos=[round(float(x), 4) for x in pos], pelvis_yaw=round(float(yaw), 4))

    def to_pelvis(self, p):
        R = mat_from_quat(self.m.body_quat[self.pelvis])
        return R.T @ (np.asarray(p) - self.m.body_pos[self.pelvis])

    def place_top_for_socket(self, q, k):
        """Top upside down with socket k at a sampled point in front of the pelvis, slightly to the turning-hand
        side; the whole top must stay on the work table."""
        r, sc = self.rng, self.sc
        Rp = mat_from_quat(self.m.body_quat[self.pelvis])
        for _ in range(50):
            yaw = r.uniform(-math.pi, math.pi)
            ps = self.m.body_pos[self.pelvis] + Rp @ np.array([r.uniform(*SOCKET_X), r.uniform(*SOCKET_Y), 0.0])
            tq = quat_mul(axis_angle_quat([0, 0, 1], yaw), Q_FLIP)
            R = mat_from_quat(tq)
            tp = ps - R @ sc.sock_local[k][0]
            tp[2] = TABLE_H + 0.0005
            c = np.array([tp + R @ np.array([sx * P["L"] / 2, sy * P["W"] / 2, 0]) for sx in (-1, 1) for sy in (-1, 1)])
            if c[:, 0].min() > TABLE_X_NEAR + 0.01 and np.abs(c[:, 1]).max() < 0.68:
                sc.set_free(q, "top", tp, tq)
                sp = self.to_pelvis(sc.socket_world(tp, tq, k)[0])
                return tp, tq, dict(socket_in_pelvis=[round(float(x), 4) for x in sp], top_yaw=round(float(yaw), 4))
        return None, None, None

    # ---- holding hand ---------------------------------------------------------------------------
    def hold_target(self, q, k, mode):
        """Holding palm pose: palm normal down, on the rim edge or the plate's inside face, 8-25 cm from socket k."""
        sc, r = self.sc, self.rng
        tp, tq = sc.get_free(q, "top")
        Rt = mat_from_quat(tq)
        sp = sc.socket_world(tp, tq, k)[0]
        hx, hy = P["L"] / 2 - P["rim_t"] / 2, P["W"] / 2 - P["rim_t"] / 2
        if mode == "rim_press":
            z = -(P["plate_t"] + P["rim_h"])
            cands = [np.array([s * hx, u, z]) for s in (-1, 1) for u in np.linspace(-hy + 0.04, hy - 0.04, 7)]
            cands += [np.array([u, s * hy, z]) for s in (-1, 1) for u in np.linspace(-hx + 0.05, hx - 0.05, 9)]
        else:   # plate_press: inside the rim, clear of the corner bosses
            z = -P["plate_t"]
            m_ = 0.05
            cands = [np.array([u, v, z]) for u in np.linspace(-hx + m_, hx - m_, 9) for v in np.linspace(-hy + m_, hy - m_, 7)
                     if not (abs(u) > P["boss_xy"][0] - 0.06 and abs(v) > P["boss_xy"][1] - 0.06)]
        W = np.array([tp + Rt @ c for c in cands])
        dist = np.linalg.norm(W[:, :2] - sp[:2], axis=1)
        # on the holding hand's own (left) side, and within its reach (the arm cannot press far out at table height)
        Wp = np.array([self.to_pelvis(w) for w in W])
        spp = self.to_pelvis(sp)
        ok = (dist > 0.08) & (dist < 0.25) & (Wp[:, 1] > spp[1] - 0.02) & (Wp[:, 0] < HOLD_X_MAX)
        if not ok.any():
            return None, None
        i = int(r.choice(np.flatnonzero(ok)))
        pt = W[i]
        x_h = np.array([0, 0, -1.0])                                    # palm normal down
        th = r.uniform(-0.6, 0.6)                                       # fingers roughly away from the robot
        zf = np.array([math.cos(th), math.sin(th), 0.0])
        R = np.c_[x_h, np.cross(zf, x_h), zf]
        hp = pt - R @ PALM - np.array([0, 0, r.uniform(0.0, 0.0012)])  # pressed in <= 1.2 mm (check allows 1.5)
        return (hp, quat_from_mat(R)), dict(mode=mode, point=[round(float(x), 4) for x in pt], dist=round(float(dist[i]), 4))

    # ---- turning hand ---------------------------------------------------------------------------
    def turn_target(self, lp, lq, gi, phi):
        """Grasp gi on a leg at (lp, lq), the hand turned by phi about the leg axis and advanced by the thread."""
        lq2 = quat_mul(lq, axis_angle_quat([0, 0, 1], phi))
        hp, hq = self.grasp_target(TURN, lp, lq2, gi)
        return hp + mat_from_quat(lq)[:, 2] * PITCH * phi / (2 * math.pi), hq

    def sweep(self, q, lp, lq, gi, depth):
        """Configs along the stroke: {phi: qpos} for phi in steps of STEP, both directions, until IK or the
        collision check fails (turning arm only; waist and holding arm stay)."""
        cfg = {0.0: q.copy()}
        for sgn in (1, -1):
            qq, n = q.copy(), 0
            while (n + 1) * STEP <= MAX_SWEEP:
                phi = sgn * (n + 1) * STEP
                if depth + PITCH * phi / (2 * math.pi) > SEATED:          # cannot turn past seated
                    break
                tgt = self.turn_target(lp, lq, gi, phi)
                q2, ok, _, _ = ik.solve(self.sc, qq, {TURN: tgt}, iters=40, restarts=1, use_waist=False,
                                        rng=self.rng, q_nom=qq)
                if not ok or not self.collision_ok(q2)[0]:
                    break
                qq, n = q2, n + 1
                cfg[phi] = qq.copy()
        return cfg

    # ---- sampler --------------------------------------------------------------------------------
    def s_two_hand(self, phase=None):
        sc, r = self.sc, self.rng
        phase = phase or PHASES[r.integers(len(PHASES))]
        q = sc.q_home.copy()
        leg = LEGS[0]
        k = int(r.integers(4))
        stance = self.set_stance()
        tp, tq, sock = self.place_top_for_socket(q, k)
        if tp is None:
            return None, "stance"
        stance.update(sock)
        if not self.layout(q, LEGS[1:], top=(tp, tq)):
            return None, "layout"
        lat, tilt = (0.0, 0.0), (0.0, 0.0)
        if phase == "F":            # held above the mouth: not engaged, any yaw, small misalignment
            depth = -r.uniform(*F_HEIGHT)
            yaw = r.uniform(0, 2 * math.pi)
            a, b = r.uniform(0, 2 * math.pi, 2)
            lat = tuple(r.uniform(0, F_LATERAL) * np.array([math.cos(a), math.sin(a)]))
            tilt = tuple(math.radians(r.uniform(0, F_TILT_DEG)) * np.array([math.cos(b), math.sin(b)]))
        else:
            depth = r.uniform(SEATED - NEAR_SEAT, SEATED) if phase == "E" else r.uniform(0.0, SEATED - NEAR_SEAT)
            yaw = sc.thread_yaw(depth) + math.radians(r.uniform(-3, 3))
        lp, lq = sc.leg_in_socket(tp, tq, k, depth, yaw, lat, tilt)
        sc.set_free(q, leg, lp, lq)
        if self._object_overlap(q, leg) < -0.0015:
            return None, "leg_overlap"
        # holding hand first (alone, natural posture), then the turning grasp with both targets (shared waist).
        # Several hold points and grasps per furniture/stance sample: most single draws fail IK, the sample is cheap
        # to keep.
        hmode = "rim_press" if r.random() < 0.5 else "plate_press"
        self.random_fingers(q, HOLD, closed=r.uniform(0.0, 0.25))
        hold = None
        for _ in range(HOLD_TRIES):
            h, hinfo = self.hold_target(q, k, hmode)
            if h is None:
                return None, "no_hold_point"
            q1, ok, _, _ = ik.solve(sc, q, {HOLD: h}, rng=r, tol_pos=HOLD_TOL)
            ok = ok and ik.natural(sc, q1, (HOLD,))
            if ok:
                hold, q = h, q1
                break
        if hold is None:
            return None, "ik_hold"
        why = "grasp_low"
        for _ in range(GRASP_TRIES):
            gi, hp, hq = self.pick_grasp(TURN, lp, lq, z_min=TABLE_H + 0.06)
            if gi is None:
                break
            q1 = q.copy()
            self.set_grasp_fingers(q1, TURN, gi, 1.0)
            q1, ok, _, _ = ik.solve(sc, q1, {TURN: (hp, hq), HOLD: hold}, rng=r, tol_pos=HOLD_TOL)
            if not (ok and ik.natural(sc, q1)):
                why = "ik_turn"
                continue
            if not self.collision_ok(q1)[0]:
                why = "collision_at_grasp"
                continue
            q = q1
            break
        else:
            return None, why
        if gi is None:
            return None, why
        if phase == "F":
            return self._finish(q, phase, k, gi, hold, hinfo, stance, depth, yaw, lp, lq,
                                dict(lateral_mm=round(1000 * float(np.hypot(*lat)), 2),
                                     tilt_deg=round(math.degrees(float(np.hypot(*tilt))), 2)))
        # stroke and the position in it
        cfg = self.sweep(q, lp, lq, gi, depth)
        phis = np.array(sorted(cfg))
        back, fwd = -phis.min(), phis.max()
        stroke = back + fwd
        if stroke < MIN_STROKE and phase != "E":
            return None, "short_stroke"
        lo, hi = PHASE_S[phase]
        s_tgt = r.uniform(lo, hi)
        phi = phis[np.argmin(np.abs(phis - (-back + s_tgt * stroke)))]
        q = cfg[float(phi)].copy()
        s = float((phi + back) / stroke) if stroke > 0 else 0.0
        # the leg turned with the hand: same grasp, leg yaw + phi, depth along the helix
        depth2 = depth + PITCH * phi / (2 * math.pi)
        lp2, lq2 = sc.leg_in_socket(tp, tq, k, depth2, yaw + phi)
        sc.set_free(q, leg, lp2, lq2)
        hand_ctrl = self.grasps[TURN]["q_squeeze"][gi]
        if phase == "D":
            # released: fingers open toward the pre-shape and the hand moved 1.5-5 cm away from the leg axis
            # (radially, +-60 deg); a wrap grasp's thumb is behind the leg, so the first collision-free try is kept
            hp0, hq0 = self._hand_pose_now(q, TURN)
            ax = mat_from_quat(lq2)[:, 2]
            rad = (hp0 - lp2) - ((hp0 - lp2) @ ax) * ax
            rad /= np.linalg.norm(rad)
            for _ in range(RELEASE_TRIES):
                dirn = mat_from_quat(axis_angle_quat(ax, r.uniform(-1.05, 1.05))) @ rad
                hp2 = hp0 + dirn * r.uniform(0.015, 0.05) + r.normal(0, 0.003, 3)
                hq2 = quat_mul(hq0, axis_angle_quat(r.normal(size=3), r.normal(0, 0.1)))
                q1 = q.copy()
                hand_ctrl = self.set_grasp_fingers(q1, TURN, gi, r.uniform(0.0, 0.3))
                q1, ok, _, _ = ik.solve(sc, q1, {TURN: (hp2, hq2)}, use_waist=False, rng=r, q_nom=q1)
                if ok and self.collision_ok(q1)[0]:
                    q = q1
                    break
            else:
                return None, "release_blocked"
        stroke_info = dict(stroke_deg=round(math.degrees(stroke), 1), stroke_back_deg=round(math.degrees(back + phi), 1),
                           stroke_fwd_deg=round(math.degrees(fwd - phi), 1), stroke_s=round(s, 3))
        return self._finish(q, phase, k, gi, hold, hinfo, stance, depth2, yaw + phi, lp2, lq2, stroke_info, hand_ctrl)

    def _finish(self, q, phase, k, gi, hold, hinfo, stance, depth, yaw, lp, lq, info, hand_ctrl=None):
        """Actuator targets (holding arm pressing), roles and meta for a sampled two-hand state."""
        sc, r, leg = self.sc, self.rng, LEGS[0]
        hand_ctrl = self.grasps[TURN]["q_squeeze"][gi] if hand_ctrl is None else hand_ctrl
        ctrl = sc.hold_ctrl(q, {TURN: hand_ctrl, HOLD: q[sc.hand_qadr[HOLD]].copy()})
        # press: the holding arm's targets come from the palm PRESS_DEPTH below the contact point, so the PD drive
        # pushes the palm onto the top (a target at the surface only holds the arm against gravity)
        hp_, hq_ = hold
        qp, okp, _, _ = ik.solve(sc, q, {HOLD: (hp_ - np.array([0, 0, PRESS_DEPTH]), hq_)}, use_waist=False, rng=r,
                                  q_nom=q, tol_pos=HOLD_TOL)
        if okp:
            ctrl[self.hold_arm_act] = sc.hold_ctrl(qp)[self.hold_arm_act]
        roles = {b: ("rest",) for b in ("top",) + LEGS[1:]}
        roles[leg] = ("socket", k, "free") if phase == "D" else ("held", TURN)
        roles["hold"] = ("touch", HOLD, "top")
        meta = dict(leg=0, socket=k, phase=phase, turn_side=TURN, hold_side=HOLD, grasp=int(gi),
                    depth=float(depth), yaw=float(yaw % (2 * math.pi)), hold=hinfo, stance=stance, **info)
        return (q, ctrl, roles, meta), ""

for _ph in PHASES:
    setattr(TwoHandGenerator, f"s_two_hand_{_ph}", (lambda ph: lambda self: self.s_two_hand(ph))(_ph))
