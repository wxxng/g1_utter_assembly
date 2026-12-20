"""Grasp banks for the Sharpa Wave hands on UTTER parts (floating hand, MuJoCo CPU).

A simple analytic sampler, standing in for OmniPnP's Dexonomy pipeline (not run here):

  leg  : wrap / pinch grasps on the tapered shaft. Palm pose sampled around the leg axis (leg axis roughly
         along the hand's thumb-pinky axis, random roll about the leg, position along the shaft, tilt and
         approach offsets), fingers closed from a sampled pre-shape. Keep-out: the threaded stub and collar.
A prehensile grasp of the top's rim wall (35 mm tall, 6 mm thick) was tried for the support hand and gave no
valid grasps with this sampler (the opposed thumb collides with the wall); the support hand presses on the rim
instead (banks.py).

Each candidate is closed with the hand base fixed (mocap) and the part held, then the part is released and
must stay within 10 mm / 10 deg of the hand under gravity along +-x, +-y, +-z of the hand frame and, for legs, a
0.15 N m torque about the leg axis both ways (the W1 screw drive peaks at 0.145 N m), 0.25 s each.
Needs thumb + 2 other fingers (or palm) in contact.

Hand frame (C_MC body, code-verified on the merged model): +z along the fingers, +x palm normal (fingers close
toward +x), +y toward the thumb for the right hand, -y for the left.

    python -m fad_sim.gen.grasps --part leg --side right --n 400 --out runs/reset/grasps_leg_right.npz
"""
from __future__ import annotations

import argparse
import math
import os
import time

import mujoco
import numpy as np

from .scene import P, ROOT, SCENE_XML, LEG_TIP_Z, axis_angle_quat, mat_from_quat, quat_from_mat, quat_mul

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SQUEEZE = 0.15                                  # rad of target lead on a blocked finger joint
KEEP_LEG_Z = (0.04, P["leg_len"] - 0.05)       # grasp centre along the leg (foot = 0), clear of stub and collar


def build_hand_scene(side, part, xml=SCENE_XML):
    src = mujoco.MjSpec.from_file(xml)
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    spec.option.gravity = [0, 0, 0]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL     # as the G1 scene (g1_utter/robot.py)
    for k, v in (("condim", 4), ("friction", [0.6, 0.01, 0.001]), ("solref", [0.004, 1])):
        setattr(spec.default.geom, k, v)
    w = spec.worldbody
    root = w.add_body(name="hand_root", mocap=True)
    fr = root.add_frame()
    hb = fr.attach_body(src.body(f"{side}_hand_C_MC"), "", "")
    hb.pos, hb.quat = [0, 0, 0], [1, 0, 0, 0]          # drop the wrist mount offset: root frame = C_MC frame
    if part == "leg":     # only part so far; a prehensile rim grasp for the support hand did not work (see banks.py)
        # leg from utter.xml (no thread pieces: grasps keep off the stub anyway)
        ut = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets", "utter", "utter.xml"))
        for mesh in ut.meshes:
            mesh.file = os.path.join(ROOT, "assets", "utter", "meshes", os.path.basename(mesh.file))
        obj = w.add_frame().attach_body(ut.body("leg0"), "o_", "")
        obj.name = "obj"
    spec.add_equality(name="hold", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                      name1="obj", name2="world", active=True, solref=[0.004, 1])
    # same collision bits as the G1 scene: hand 2/1 (no self-collision), parts 1/3
    for g in spec.body("obj").geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = 1, 3
    # finger actuators come along with the attached hand (same gains as the G1 scene)
    m = spec.compile()
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            m.dof_damping[m.jnt_dofadr[j]] = 0.183
            m.dof_armature[m.jnt_dofadr[j]] = 0.00265
    # weld holds the part at the origin of the world (relpose given explicitly, not taken from qpos0)
    m.eq_data[m.equality("hold").id, :11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    return m


class HandSampler:
    def __init__(self, side, part, seed=0):
        self.side, self.part = side, part
        self.m = build_hand_scene(side, part)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        m = self.m
        self.hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.names = [m.joint(j).name for j in self.hinges]
        self.qadr = m.jnt_qposadr[self.hinges]
        self.lo, self.hi = m.jnt_range[self.hinges, 0], m.jnt_range[self.hinges, 1]
        self.obj = m.body("obj").id
        self.obj_qadr = m.jnt_qposadr[m.body_jntadr[self.obj]]
        self.obj_dadr = m.jnt_dofadr[m.body_jntadr[self.obj]]
        self.hand_body = m.body(f"{side}_hand_C_MC").id
        self.eq = m.equality("hold").id
        self.finger_of_body = {}
        for b in range(m.nbody):
            n = m.body(b).name
            for f in FINGERS:
                if f"_{f}_" in n:
                    self.finger_of_body[b] = f
            if n.endswith("hand_C_MC"):
                self.finger_of_body[b] = "palm"
        self.flex = np.array([("FE" in n or "PIP" in n or "DIP" in n or n.endswith("_IP")) for n in self.names])
        self.ysign = 1.0 if side == "right" else -1.0

    # ---- sampling ------------------------------------------------------------------------------
    def preshape(self):
        r = self.rng
        q = np.zeros(len(self.names))
        for i, n in enumerate(self.names):
            if "thumb_CMC_FE" in n:
                q[i] = r.uniform(0.6, 1.4)          # thumb opposed
            elif "thumb_CMC_AA" in n or "thumb_MCP_AA" in n:
                q[i] = r.uniform(-0.2, 0.2)
            elif "AA" in n:
                q[i] = r.uniform(-0.15, 0.15)
            elif self.flex[i]:
                q[i] = r.uniform(0.0, 0.25)
        return np.clip(q, self.lo, self.hi)

    def sample_pose(self):
        """Hand base pose in the object frame (pos, quat)."""
        r = self.rng
        if self.part == "leg":
            zc = r.uniform(*KEEP_LEG_Z)
            rad = P["leg_r_foot"] + (P["leg_r_top"] - P["leg_r_foot"]) * zc / P["leg_len"]
            # hand frame axes in the leg frame: y_h ~ +-leg axis, x_h (palm normal) points at the axis
            phi = r.uniform(0, 2 * math.pi)                      # side of the leg the palm is on
            n_in = -np.array([math.cos(phi), math.sin(phi), 0])  # from palm toward the axis
            y_h = np.array([0, 0, 1.0]) * (1 if r.random() < 0.5 else -1)
            x_h = n_in
            z_h = np.cross(x_h, y_h)
            R = np.c_[x_h, y_h, z_h]
            # tilts: about the palm normal (leg crosses the palm diagonally) and about z_h
            R = R @ mat_from_quat(axis_angle_quat([1, 0, 0], r.uniform(-0.5, 0.5)))
            R = R @ mat_from_quat(axis_angle_quat([0, 0, 1], r.uniform(-0.25, 0.25)))
            # leg axis point in the hand frame: in front of the palm, at mid-finger height (power) or tips (pinch)
            kind = r.random()
            if kind < 0.7:
                c_h = np.array([0.018 + rad + r.uniform(-0.004, 0.01), 0.0 + r.uniform(-0.015, 0.015), r.uniform(0.07, 0.11)])
            else:
                c_h = np.array([0.03 + rad + r.uniform(0, 0.015), r.uniform(-0.01, 0.02) * self.ysign, r.uniform(0.11, 0.15)])
            axis_pt = np.array([0, 0, zc])
            pos = axis_pt - R @ c_h
            return pos, quat_from_mat(R), dict(z=zc, kind=0 if kind < 0.7 else 1)

    # ---- simulation ----------------------------------------------------------------------------
    def _reset(self, pos, quat, q0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.mocap_pos[0], d.mocap_quat[0] = pos, quat
        d.qpos[self.qadr] = q0
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = 0
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = [1, 0, 0, 0]
        d.eq_active[self.eq] = 1
        m.opt.gravity[:] = 0
        d.ctrl[:] = q0
        mujoco.mj_forward(m, d)

    def _min_dist(self):
        d = self.d
        return min([d.contact[i].dist for i in range(d.ncon)], default=0.0)

    def _touching(self):
        m, d = self.m, self.d
        f = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for a, b in ((b1, b2), (b2, b1)):
                if b == self.obj and a in self.finger_of_body:
                    f.add(self.finger_of_body[a])
        return f

    def _obj_in_hand(self):
        d = self.d
        Rh = d.xmat[self.hand_body].reshape(3, 3)
        p = Rh.T @ (d.xpos[self.obj] - d.xpos[self.hand_body])
        R = Rh.T @ d.xmat[self.obj].reshape(3, 3)
        return p, R

    def try_one(self):
        m, d = self.m, self.d
        pos, quat, info = self.sample_pose()
        q0 = self.preshape()
        self._reset(pos, quat, q0)
        if self._min_dist() < -0.0005:
            return None, "start_penetration"
        # close: flex targets advance at 4 rad/s but never more than SQUEEZE ahead of the joint, so a finger
        # that is blocked by the part pushes with about kp * SQUEEZE (no runaway squeeze)
        q_close = self.lo + 0.95 * (self.hi - self.lo)
        tgt = q0.copy()
        for i in range(400):
            q = d.qpos[self.qadr]
            tgt[self.flex] = np.minimum(np.minimum(tgt[self.flex] + 4.0 * m.opt.timestep, q_close[self.flex]),
                                        q[self.flex] + SQUEEZE)
            d.ctrl[:] = tgt
            mujoco.mj_step(m, d)
        touch = self._touching()
        if "thumb" not in touch or len(touch - {"thumb"}) < 2:
            return None, "few_contacts"
        # release the part and let it settle into the grasp at zero gravity (the weld carried 15-45 N of finger
        # squeeze imbalance in tests; the free part moves to where the fingers balance)
        d.eq_active[self.eq] = 0
        for _ in range(300):
            mujoco.mj_step(m, d)
        touch = self._touching()
        if "thumb" not in touch or len(touch - {"thumb"}) < 2:
            return None, "lost_in_settle"
        squeeze = tgt.copy()
        q_grasp = d.qpos[self.qadr].copy()
        state = d.qpos.copy()
        p0, R0 = self._obj_in_hand()
        if self.part == "leg":     # contact centre must stay off the stub/collar after the settle
            zc = float((R0.T @ (-p0))[2])  # hand origin along the leg axis, rough check
            if not (KEEP_LEG_Z[0] - 0.03 < zc < KEEP_LEG_Z[1] + 0.03):
                return None, "keep_out"
        Rh = d.xmat[self.hand_body].reshape(3, 3)
        dirs = [Rh[:, i] * s for i in range(3) for s in (1, -1)]
        tests = [(9.81 * g, 0.0) for g in dirs]
        if self.part == "leg":
            za = d.xmat[self.obj].reshape(3, 3)[:, 2]
            tests += [(np.zeros(3), 0.15), (np.zeros(3), -0.15)]
        worst = (0.0, 0.0)
        for gvec, tau in tests:
            d.qpos[:] = state
            d.qvel[:] = 0
            m.opt.gravity[:] = gvec
            mujoco.mj_forward(m, d)
            for _ in range(250):
                d.xfrc_applied[self.obj, 3:] = tau * d.xmat[self.obj].reshape(3, 3)[:, 2] if self.part == "leg" else 0
                mujoco.mj_step(m, d)
            d.xfrc_applied[:] = 0
            p, R = self._obj_in_hand()
            dp = np.linalg.norm(p - p0)
            dr = math.degrees(math.acos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))
            worst = (max(worst[0], dp), max(worst[1], dr))
            if dp > 0.01 or dr > 10 or not np.isfinite(d.qpos).all():
                m.opt.gravity[:] = 0
                return None, "slip"
        m.opt.gravity[:] = 0
        # grasp = hand base pose in the object frame
        Rh0 = mat_from_quat(quat)
        hp = -R0.T @ p0
        hR = R0.T
        return dict(hand_pos=hp, hand_quat=quat_from_mat(hR), q_grasp=q_grasp, q_pre=q0, q_squeeze=squeeze,
                    fingers=sorted(touch), slip_mm=1000 * worst[0], slip_deg=worst[1], z=info["z"], kind=info["kind"]), "ok"


def build_bank(part, side, n, seed=0, max_tries=None, log_every=50):
    hs = HandSampler(side, part, seed)
    out, reasons = [], {}
    tries = 0
    t0 = time.time()
    max_tries = max_tries or 40 * n
    while len(out) < n and tries < max_tries:
        tries += 1
        g, why = hs.try_one()
        reasons[why] = reasons.get(why, 0) + 1
        if g is not None:
            out.append(g)
            if len(out) % log_every == 0:
                print(f"{part}/{side}: {len(out)}/{tries} kept, {time.time() - t0:.0f} s, {reasons}", flush=True)
    bank = {k: np.array([g[k] for g in out]) for k in ("hand_pos", "hand_quat", "q_grasp", "q_pre", "q_squeeze",
                                                        "slip_mm", "slip_deg", "z", "kind")}
    bank["n_fingers"] = np.array([len(g["fingers"]) for g in out])
    bank["joint_names"] = np.array(hs.names)
    bank["tries"] = tries
    bank["reasons"] = str(reasons)
    return bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="leg", choices=["leg"])
    ap.add_argument("--side", default="right", choices=["left", "right"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = build_bank(a.part, a.side, a.n, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **b)
    print(a.out, len(b["hand_pos"]), "grasps from", b["tries"], "tries", b["reasons"])
