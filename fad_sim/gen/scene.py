"""G1 + Sharpa + UTTER scene for reset generation (MuJoCo CPU reference model).

Reset states are generated on the MuJoCo model that `g1_utter.robot.build(coupling="convex")` writes
(pelvis fixed, legs removed, hands collide, convex thread pieces). States are saved in a simulator-neutral
form too (body poses + joint positions by name, see banks.py), so a Newton / Isaac env can load them.

The scene XML is machine-specific (absolute mesh paths to the G1 + Sharpa meshes, not shipped), so it is
built once per machine:

    G1_SHARPA_DIR=... python -m g1_utter.robot convex      # needs mujoco 3.3.x; see the note below

Note: g1_utter/robot.py fails on mujoco 3.12 (the CPU pin) at `j.damping = kd` (damping became a
3-vector in MjsJoint). The written XML loads fine on 3.12. A fix belongs in an up/ PR, not here.
"""
from __future__ import annotations

import json
import math
import os
import re

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = json.load(open(os.path.join(ROOT, "assets", "utter", "utter_params.json")))
SCENE_XML = os.environ.get("FAD_G1_SCENE", os.path.join(ROOT, "assets", "scene_g1", "scene_g1_convex.xml"))

DT = 0.001                      # convex threads need dt 1 ms (g1_utter/thread_convex.py)
LEG_TIP_Z = P["leg_len"] + P["collar_t"] + P["stub_len"]   # leg frame: foot -> stub tip
STUB_BASE_Z = P["leg_len"] + P["collar_t"]
SEAT_DEPTH = P["stub_len"]      # tip depth below the socket mouth when seated (tests/test_convex_thread.py)
PITCH = P["pitch"]
TABLE_H = 0.68                  # g1_utter/robot.py
TABLE_X, TABLE_HALF = 0.67, (0.45, 0.70)

FINGER = re.compile(r"(left|right)_(thumb|index|middle|ring|pinky)_")
ARM = re.compile(r"(left|right)_(shoulder|elbow|wrist)_")
WAIST = re.compile(r"waist_")


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def mat_from_quat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def axis_angle_quat(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[math.cos(ang / 2), math.sin(ang / 2) * axis]


def random_quat(rng):
    u = rng.random(3)
    return np.array([math.sqrt(1 - u[0]) * math.sin(2 * math.pi * u[1]), math.sqrt(1 - u[0]) * math.cos(2 * math.pi * u[1]),
                     math.sqrt(u[0]) * math.sin(2 * math.pi * u[2]), math.sqrt(u[0]) * math.cos(2 * math.pi * u[2])])


def thread_yaw(depth):
    """Leg yaw (about the socket axis) at which the convex ridges interleave for a given tip depth.

    g1_utter/thread_convex.py puts the male helix at z = pitch * th / 2pi on the stub and the female helix half a
    pitch off in the socket, so they interleave when z_stub_base - pitch * yaw / 2pi = 0 (mod pitch). Right-hand
    thread: turning by +yaw about the socket axis (+z into the socket) advances the leg by pitch * yaw / 2pi.
    """
    z_base = depth - P["stub_len"]              # stub base along the socket axis (negative: outside)
    return (2 * math.pi * z_base / PITCH) % (2 * math.pi)


def leg_pose_in_socket(sock_pos, sock_quat, depth, yaw, lateral=(0.0, 0.0), tilt=(0.0, 0.0)):
    """World pose (foot origin, quat) of a leg whose tip is `depth` past the socket mouth, turned `yaw` about the axis.

    lateral: tip offset (x, y) in the socket frame [m]; tilt: rotation of the leg axis about the socket x and y
    axes [rad], about the tip (the W1 mouth perturbations).
    """
    Rs = mat_from_quat(sock_quat)
    q_rel = axis_angle_quat([0, 0, 1], yaw)
    if tilt[0] or tilt[1]:
        tv = np.array([tilt[0], tilt[1], 0.0])
        ang = np.linalg.norm(tv)
        q_rel = quat_mul(axis_angle_quat(tv / ang, ang), q_rel)
    R_rel = mat_from_quat(q_rel)
    tip_s = np.array([lateral[0], lateral[1], depth])
    foot_s = tip_s - R_rel @ np.array([0, 0, LEG_TIP_Z])
    return np.asarray(sock_pos) + Rs @ foot_s, quat_mul(sock_quat, q_rel)


class Scene:
    """Compiled G1 scene plus the index maps the generators need."""

    def __init__(self, xml=SCENE_XML):
        if not os.path.exists(xml):
            raise FileNotFoundError(f"{xml} missing: build it with `python -m g1_utter.robot convex` (see module doc)")
        self.xml = xml
        m = mujoco.MjModel.from_xml_path(xml)
        m.opt.timestep = DT
        self.m = m
        self.d = mujoco.MjData(m)
        self.key_home = m.key("home").id
        mujoco.mj_resetDataKeyframe(m, self.d, self.key_home)
        mujoco.mj_forward(m, self.d)
        self.q_home = self.d.qpos.copy()
        self.ctrl_home = self.d.ctrl.copy()
        jn = [m.joint(j).name for j in range(m.njnt)]
        self.joint_names = jn
        self.act_joint = np.array([m.actuator_trnid[a, 0] for a in range(m.nu)])
        self.act_qadr = m.jnt_qposadr[self.act_joint]
        self.act_dadr = m.jnt_dofadr[self.act_joint]
        self.kp = m.actuator_gainprm[:, 0].copy()
        self.body = {n: m.body(n).id for n in ["top", "leg0", "leg1", "leg2", "leg3", "left_hand_C_MC", "right_hand_C_MC"]}
        self.free_qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in ["top", "leg0", "leg1", "leg2", "leg3"]}
        self.free_dadr = {n: m.jnt_dofadr[m.joint(n).id] for n in ["top", "leg0", "leg1", "leg2", "leg3"]}
        # socket frames in the top frame (bodies are children of top with fixed pose in convex mode)
        self.sock_local = []
        for k in range(4):
            b = m.body(f"socket{k}").id
            self.sock_local.append((m.body_pos[b].copy(), m.body_quat[b].copy()))
        self.hand_joints = {s: [j for j in range(m.njnt) if jn[j].startswith(s) and FINGER.search(jn[j])] for s in ("left", "right")}
        self.arm_joints = {s: [j for j in range(m.njnt) if jn[j].startswith(s) and ARM.search(jn[j])] for s in ("left", "right")}
        self.waist_joints = [j for j in range(m.njnt) if WAIST.search(jn[j])]
        self.hand_qadr = {s: m.jnt_qposadr[self.hand_joints[s]] for s in self.hand_joints}
        self.hand_act = {s: np.array([np.where(self.act_joint == j)[0][0] for j in self.hand_joints[s]]) for s in self.hand_joints}
        self.robot_bodies = set()
        pel = m.body("pelvis").id
        for b in range(m.nbody):
            r = b
            while r and r != pel:
                r = m.body_parentid[r]
            if r == pel:
                self.robot_bodies.add(b)
        self.thread_geoms = np.array([bool(m.geom_contype[g] & 8) for g in range(m.ngeom)])
        self.geom_body = m.geom_bodyid.copy()
        self.object_body_ids = {m.body(n).id: n for n in ["top", "leg0", "leg1", "leg2", "leg3"]}

    # ---- object poses -------------------------------------------------------------------------
    def set_free(self, qpos, name, pos, quat):
        a = self.free_qadr[name]
        qpos[a:a + 3] = pos
        qpos[a + 3:a + 7] = np.asarray(quat) / np.linalg.norm(quat)

    def get_free(self, qpos, name):
        a = self.free_qadr[name]
        return qpos[a:a + 3].copy(), qpos[a + 3:a + 7].copy()

    def socket_world(self, top_pos, top_quat, k):
        """World pose of socket k (mouth centre, +z into the socket) for a given top pose."""
        lp, lq = self.sock_local[k]
        R = mat_from_quat(top_quat)
        return top_pos + R @ lp, quat_mul(top_quat, lq)

    def leg_in_socket(self, top_pos, top_quat, k, depth, yaw, lateral=(0.0, 0.0), tilt=(0.0, 0.0)):
        """World pose of a leg in socket k of a top at (top_pos, top_quat); see leg_pose_in_socket."""
        sp, sq = self.socket_world(top_pos, top_quat, k)
        return leg_pose_in_socket(sp, sq, depth, yaw, lateral, tilt)

    thread_yaw = staticmethod(lambda depth: thread_yaw(depth))

    # ---- robot ----------------------------------------------------------------------------------
    def hold_ctrl(self, qpos, hand_ctrl=None):
        """Actuator targets that hold the robot at qpos, with a static gravity offset (target += bias / kp)."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        ctrl = qpos[self.act_qadr] + d.qfrc_bias[self.act_dadr] / self.kp
        if hand_ctrl:
            for s, c in hand_ctrl.items():
                ctrl[self.hand_act[s]] = c
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        return np.clip(ctrl, lo, hi)

    def contacts(self):
        """List of (body1, body2, dist, is_thread) for the current data."""
        m, d = self.m, self.d
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            out.append((self.geom_body[c.geom1], self.geom_body[c.geom2], c.dist,
                        self.thread_geoms[c.geom1] and self.thread_geoms[c.geom2]))
        return out
