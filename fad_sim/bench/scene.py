"""Scenes and scripted controllers shared by the benches (UTTER with convex threads, from g1_utter/).

g1_utter/ is imported, never changed. Conventions follow tests/test_convex_thread.py and tests/test_flip.py:
a leg starts 1.5 mm outside socket k's mouth, axis on the socket axis (+z into the socket), at a start yaw;
it is "seated" when the stub tip is deeper than stub_len - 1.5 mm.
"""
import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from g1_utter.robot import utter_only_spec            # noqa: E402
from g1_utter.thread_convex import THREAD_BIT, PITCH, P, add_convex_threads   # noqa: E402

from .backend import quat_mul, yaw_quat               # noqa: E402

SEAT = P["stub_len"]            # tip depth with the collar on the boss (m)
SEATED_TOL = 0.0015             # seated: depth > SEAT - SEATED_TOL (tests/test_convex_thread.py, film_record.py)
MOUTH_GAP = 0.0015              # start 1.5 mm outside the mouth
LEG_REACH = P["leg_len"] + P["collar_t"] + P["stub_len"]   # foot (leg origin) to stub tip


def build(radial_clear=0.0003, axial_clear=0.0002, solref=0.0015, dt=0.001, seg_deg=20.0, hand=False, scene=None):
    """Compile the UTTER-only convex-thread model (default) or a scene xml (e.g. the G1 convex scene).

    hand=True adds a mocap body "hand" and four inactive welds hand_leg{j} (identity relpose: the leg
    frame sits on the hand frame), used by the chained evaluation to carry legs.
    """
    if scene:
        spec = mujoco.MjSpec.from_file(scene)
    else:
        spec = utter_only_spec()
        add_convex_threads(spec, seg_deg=seg_deg, radial_clear=radial_clear, axial_clear=axial_clear, solref=(solref, 1.0))
    spec.option.timestep = dt
    if hand:
        b = spec.worldbody.add_body(name="hand", mocap=True, pos=[0, 0, 1.0])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], contype=0, conaffinity=0,
                   rgba=[0.9, 0.2, 0.2, 0.6], group=5)
        for j in range(4):
            spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"hand_leg{j}", name1="hand", name2=f"leg{j}",
                              objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, solref=[0.01, 1],
                              data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1])
    m = spec.compile()
    return m


def thread_mask(m):
    """Geoms on the thread collision bit (ridge pieces, leg cores, bore walls)."""
    return (m.geom_contype & THREAD_BIT) != 0


def ridge_geoms(m):
    """Thread ridge pieces only (leg{j}_thr*, sock{k}_thr*)."""
    names = [m.geom(g).name for g in range(m.ngeom)]
    return np.array([("_thr" in n) for n in names])


class Ids:
    """Body / site / qpos indices of the UTTER parts in a compiled model."""

    def __init__(self, m):
        self.top = m.body("top").id
        self.sock = np.array([m.body(f"socket{k}").id for k in range(4)])
        self.leg = np.array([m.body(f"leg{j}").id for j in range(4)])
        self.tip = np.array([m.site(f"leg{j}_tip").id for j in range(4)])
        self.leg_qadr = np.array([m.jnt_qposadr[m.joint(f"leg{j}").id] for j in range(4)])
        self.free_bodies = np.array([m.jnt_bodyid[i] for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE])
        self.hand_eq = np.array([m.equality(f"hand_leg{j}").id for j in range(4)]) if _has_eq(m, "hand_leg0") else None


def _has_eq(m, name):
    try:
        m.equality(name)
        return True
    except KeyError:
        return False


def initial_qpos(m):
    d = mujoco.MjData(m)
    if m.nkey and _has_key(m, "home"):
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    return d


def _has_key(m, name):
    try:
        m.key(name)
        return True
    except KeyError:
        return False


def mouth_pose(d0, ids, k, yaw, gap=MOUTH_GAP):
    """Leg free-joint pose (pos, quat) with the tip `gap` outside socket k, axis on the socket axis, at `yaw`."""
    s = ids.sock[k]
    R = d0.xmat[s].reshape(3, 3)
    pos = d0.xpos[s] + R[:, 2] * (-gap - LEG_REACH)
    quat = quat_mul(d0.xquat[s], yaw_quat(yaw))
    return pos, quat


def screw_start(m, nworld, pairs=None, yaws=None):
    """qpos (N, nq) for the batched one-leg-per-world seating used by G2 / G4 / film_record.py."""
    d0 = initial_qpos(m); ids = Ids(m)
    pairs = pairs or [(w % 4, (w + 1) % 4) for w in range(nworld)]
    yaws = 0.7 * np.arange(nworld) if yaws is None else np.asarray(yaws)
    Q = np.repeat(d0.qpos[None], nworld, 0)
    for w, (k, j) in enumerate(pairs):
        pos, quat = mouth_pose(d0, ids, k, yaws[w])
        a = ids.leg_qadr[j]; Q[w, a:a + 3] = pos; Q[w, a + 3:a + 7] = quat
    return Q, np.array(pairs), yaws


def _w(k, w):
    return np.arange(len(k)) if w is None else np.broadcast_to(w, np.shape(k))


def socket_axis(st, ids, k, w=None):
    """(N, 3) socket +z (into the socket) for socket index k (N,) in world w (N,; default: world i for entry i)."""
    w = _w(k, w)
    return st["xmat"][w, ids.sock[k]].reshape(-1, 3, 3)[..., 2]


def depth(st, ids, k, j, w=None):
    """(N,) tip depth of leg j in socket k (m), measured along the socket axis from the mouth."""
    w = _w(k, w); z = socket_axis(st, ids, k, w)
    return ((st["site_xpos"][w, ids.tip[j]] - st["xpos"][w, ids.sock[k]]) * z).sum(-1)


def off_axis(st, ids, k, j, w=None):
    w = _w(k, w); z = socket_axis(st, ids, k, w)
    r = st["site_xpos"][w, ids.tip[j]] - st["xpos"][w, ids.sock[k]]
    return np.linalg.norm(r - (r * z).sum(-1, keepdims=True) * z, axis=-1)


def rel_spin(st, ids, k, j, w=None):
    """(N,) spin of leg j about socket k's axis relative to the top (rad/s)."""
    w = _w(k, w); z = socket_axis(st, ids, k, w)
    om = st["cvel"][w, ids.leg[j], 0:3] - st["cvel"][w, ids.top, 0:3]
    return (om * z).sum(-1)


def torque_push_law(spin, tau0=0.12, gain=0.004, target=2 * math.pi, limit=0.3):
    """tests/test_convex_thread.py: drive the spin toward 1 turn/s, torque clipped to +-0.3 N m."""
    return np.clip(tau0 + gain * (target - spin), -limit, limit)


def read(be, names=("xpos", "xmat", "xquat", "cvel", "site_xpos")):
    return {n: be.get(n) for n in names}


__all__ = ["SEAT", "SEATED_TOL", "PITCH", "P", "build", "thread_mask", "ridge_geoms", "Ids", "initial_qpos",
           "mouth_pose", "screw_start", "socket_axis", "depth", "off_axis", "rel_spin", "torque_push_law", "read"]
