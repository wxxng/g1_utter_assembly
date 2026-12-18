"""Simulated measurement bench: one leg screwed into one socket, driven like the real bench.

The real bench (see real2sim/PROTOCOL.md) holds the UTTER top upside down, so the socket
mouth faces up, and turns one leg by its foot with a driver whose torque is logged. This
module builds the same thing in MuJoCo from a parameter dict, so that every sim run can be
paired with a real run under the same start angle, axial load, speed or torque.

  driver : body on the socket axis with one hinge (the leg's turn). Its actuator is either a
           velocity servo (torque-angle run) or a constant torque (spin run). The logged torque
           is the actuator force, i.e. what a torque sensor in the drive line reads.
  leg    : child of the driver. Slide along the axis (free), plus small lateral slides and tilts
           with weak springs: the chuck holds the foot loosely, so the thread centres the leg.
  socket : fixed. Ring of NSEG boxes for the bore wall (as in g1_utter/asset.py), a floor, and
           the female ridge pieces of g1_utter/thread_convex.py.

Thread geometry comes from g1_utter.thread_convex (profile, _piece) with the module's
parameters swapped for the ones passed in, so the rig uses the same piece shapes, the same
lead wedges and the same contact bits as the full model. g1_utter/ itself is not modified.

Sign convention: +angle and +torque tighten (right-hand thread, about the into-socket axis).
Start angle: 0 deg = "click" phase, where the male ridge end passes the female ridge end. A
start angle s puts the leg s degrees back (loosening side) of the click, as in the protocol.

Coupling "helical" has no thread contact: its resistance is the follower hinge's
frictionloss + damping, so its candidate is computed in closed form (helical_frictionloss).
"""
from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from g1_utter import thread_convex as tc

NSEG = 16
G = 9.81
DRIVER_INERTIA = 1e-4        # kg m^2 about the axis: chuck + adapter of the drive line
RAMP_S = 0.3                 # torque-angle runs ramp the drive speed up over this time

# parameters the fit searches over, with the values the repository uses today
FIT_DEFAULTS = dict(
    thread_friction=0.3,      # sliding friction of the thread pieces (thread_convex kw friction[0])
    radial_clear=0.0003,      # m, crest-to-root radial clearance (thread_convex radial_clear)
    solref_tc=0.0015,         # s, time constant of thread contacts (thread_convex solref[0])
    frictionloss=0.0,         # N m, extra Coulomb drag on the turn (0 in convex mode today)
)


def base_params(p: dict | None = None) -> dict:
    """Geometry + mass parameters: the repository's utter_params.json, overridden by p."""
    out = copy.deepcopy(tc.P)
    out.update(FIT_DEFAULTS)
    if p:
        out.update(p)
    return out


@contextlib.contextmanager
def _thread_params(p: dict):
    """Swap thread_convex's module-level parameters (P, PITCH) for p while building."""
    P0, PITCH0 = tc.P, tc.PITCH
    tc.P = dict(P0, **{k: p[k] for k in P0 if k in p})
    tc.PITCH = p["pitch"]
    try:
        yield
    finally:
        tc.P, tc.PITCH = P0, PITCH0


def _along(z0, z1, zoff, pitch, seg, a):
    """Piece poses (z, angle) of the helix z = pitch * angle / 2pi + zoff inside [z0, z1]
    (same rule as thread_convex.add_convex_threads.along)."""
    out = []
    n0 = math.floor((z0 - zoff) / pitch * 2 * math.pi / seg) - 1
    n1 = math.ceil((z1 - zoff) / pitch * 2 * math.pi / seg) + 1
    for n in range(n0, n1 + 1):
        th = n * seg
        z = pitch * th / (2 * math.pi) + zoff
        if z0 + a <= z <= z1 - a:
            out.append((z, th))
    return out


def _zquat(th):
    return [math.cos(th / 2), 0, 0, math.sin(th / 2)]


@dataclass
class Rig:
    model: mujoco.MjModel
    params: dict
    click_yaw: float               # rad, driver angle of the click phase
    tip_seat: float                # m, tip depth when the collar sits on the boss
    n_male: int
    n_female: int
    ids: dict = field(default_factory=dict)


def build(p: dict | None = None, seg_deg=20.0, axial_clear=0.0002, dt=0.001, gap=0.001, lead=True,
          lateral_k=50.0, tilt_k=0.05, extra_inertia=0.0) -> Rig:
    """Compile the bench for parameter dict p (see base_params). extra_inertia (kg m^2) is added
    to the turn: spool + string + hanging mass of a spin test, or the driver's rotor."""
    p = base_params(p)
    seg = math.radians(seg_deg)
    with _thread_params(p):
        pr = tc.profile(p["radial_clear"], axial_clear)
        emb = 0.0005
        male = tc._piece(pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg)
        female = tc._piece(pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg)
        male_end = tc._piece(pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg, point=+1)
        female_end = tc._piece(pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg, point=-1)
    pitch = p["pitch"]
    bit = tc.THREAD_BIT

    spec = mujoco.MjSpec()
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.gravity = [0, 0, -G]
    for name, v in (("thread_male_piece", male), ("thread_female_piece", female),
                    ("thread_male_end", male_end), ("thread_female_end", female_end)):
        spec.add_mesh(name=name, uservert=v.flatten().tolist())
    kw = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=bit, conaffinity=bit, condim=3,
              friction=[p["thread_friction"], 0.005, 0.0001], solref=[p["solref_tc"], 1.0], mass=0)
    wood = dict(friction=[0.6, 0.01, 0.001], solref=[0.004, 1.0], condim=4)

    # socket frame: origin at the mouth, +z into the socket = world -z (top upside down)
    flip = [0, 1, 0, 0]
    sock = spec.worldbody.add_body(name="socket", pos=[0, 0, 0.5], quat=flip)
    ring_t = p["boss_r"] - p["sock_r"]
    seg_w = 2 * p["boss_r"] * math.tan(math.pi / NSEG)
    for j in range(NSEG):
        th = 2 * math.pi * j / NSEG
        rc = p["sock_r"] + ring_t / 2
        sock.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[ring_t / 2, seg_w / 2, p["sock_depth"] / 2],
                      pos=[rc * math.cos(th), rc * math.sin(th), p["sock_depth"] / 2], quat=_zquat(th),
                      contype=1 | bit, conaffinity=1 | bit, **wood)
    sock.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p["boss_r"], 0.005, 0],
                  pos=[0, 0, p["sock_depth"] + 0.005], **wood)
    fpos = _along(0.0, p["sock_depth"], pitch / 2, pitch, seg, pr["a"])
    for i, (z, th) in enumerate(fpos):
        sock.add_geom(name=f"sock_thr{i}", meshname="thread_female_end" if lead and i == 0 else "thread_female_piece",
                      pos=[0, 0, z], quat=_zquat(th), **kw)
    sock.add_site(name="mouth", pos=[0, 0, 0])

    # driver on the same axis; leg frame = socket frame turned by the driver hinge
    z_tip = p["leg_len"] + p["collar_t"] + p["stub_len"]
    drv = spec.worldbody.add_body(name="driver", pos=[0, 0, 0.5], quat=flip)
    drv.add_joint(name="turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], frictionloss=p["frictionloss"],
                  damping=0.0, armature=DRIVER_INERTIA + extra_inertia)
    drv.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], contype=0, conaffinity=0, mass=0.001)
    leg = drv.add_body(name="leg", pos=[0, 0, -(z_tip + gap)])
    leg.add_joint(name="axial", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=0.05)
    for ax, nm in (([1, 0, 0], "lat_x"), ([0, 1, 0], "lat_y")):
        leg.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, stiffness=lateral_k, damping=0.5,
                      range=[-0.003, 0.003], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
    for ax, nm in (([1, 0, 0], "tilt_x"), ([0, 1, 0], "tilt_y")):
        leg.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax, stiffness=tilt_k, damping=0.005,
                      range=[-0.1, 0.1], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
    leg.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.5 * (p["leg_r_top"] + p["leg_r_foot"]), p["leg_len"] / 2, 0],
                 pos=[0, 0, p["leg_len"] / 2], contype=0, conaffinity=0, mass=0)
    z0 = p["leg_len"]
    leg.add_geom(name="collar", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p["collar_r"], p["collar_t"] / 2, 0],
                 pos=[0, 0, z0 + p["collar_t"] / 2], mass=0, **wood)
    leg.add_geom(name="core", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[pr["m_root"], p["stub_len"] / 2, 0],
                 pos=[0, 0, z0 + p["collar_t"] + p["stub_len"] / 2], contype=1 | bit, conaffinity=1 | bit, mass=0, **wood)
    leg.explicitinertial = True             # same inertial as the asset's legs
    leg.mass = p["mass_leg"]
    leg.ipos = [0, 0, p["leg_len"] * 0.55]
    leg.inertia = [0.0018, 0.0018, 0.00003]
    z_stub = z0 + p["collar_t"]
    mpos = _along(0.0, p["stub_len"], 0.0, pitch, seg, pr["a"])
    for i, (z, th) in enumerate(mpos):
        leg.add_geom(name=f"leg_thr{i}", meshname="thread_male_end" if lead and i == len(mpos) - 1 else "thread_male_piece",
                     pos=[0, 0, z_stub + z], quat=_zquat(th), **kw)
    leg.add_site(name="tip", pos=[0, 0, z_tip])

    spec.add_actuator(name="servo", target="turn", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[1.0] + [0] * 9,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, 0, -1.0] + [0] * 7,
                      forcerange=[-3.0, 3.0], forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE)
    spec.add_actuator(name="motor", target="turn", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[1.0] + [0] * 9)
    m = spec.compile()
    ids = dict(turn=m.joint("turn").id, axial=m.joint("axial").id, leg=m.body("leg").id,
               servo=m.actuator("servo").id, motor=m.actuator("motor").id, tip=m.site("tip").id,
               mouth=m.site("mouth").id, sock=m.body("socket").id)
    rig = Rig(m, p, 0.0, p["stub_len"], len(mpos), len(fpos), ids)
    rig.click_yaw = find_click(rig)
    return rig


def find_click(rig: Rig, axial_load=3.0, speed_rps=0.5, t_max=2.6) -> float:
    """Driver angle of the click, found the way it is found by hand: rest the leg on the mouth,
    turn it backwards slowly and note where it drops (the male ridge end passes the female one)."""
    m, ids = rig.model, rig.ids
    d = mujoco.MjData(m)
    qa = m.jnt_qposadr[ids["turn"]]
    zs = None
    kv = 2.0
    g0, b0 = m.actuator_gainprm[ids["servo"], 0], m.actuator_biasprm[ids["servo"], 2]
    m.actuator_gainprm[ids["servo"], 0] = kv
    m.actuator_biasprm[ids["servo"], 2] = -kv
    mujoco.mj_forward(m, d)
    zs = d.xmat[ids["sock"]].reshape(3, 3)[:, 2]
    push = (axial_load - rig.params["mass_leg"] * G) * zs
    A, Z = [], []
    settle = 0.3
    for i in range(int(round(t_max / m.opt.timestep))):
        d.xfrc_applied[ids["leg"], :3] = push
        d.ctrl[ids["servo"]] = -2 * math.pi * speed_rps * min(1.0, max(0.0, d.time - settle) / RAMP_S)
        mujoco.mj_step(m, d)
        if d.time >= settle:
            A.append(d.qpos[qa]); Z.append(_depth(rig, d))
    m.actuator_gainprm[ids["servo"], 0], m.actuator_biasprm[ids["servo"], 2] = g0, b0
    A, Z = np.array(A), np.array(Z)
    k = int(round(0.03 / m.opt.timestep))                 # depth gained over 30 ms
    jump = Z[k:] - Z[:-k]
    i = int(np.argmax(jump))
    if jump[i] < 0.3 * rig.params["pitch"]:
        raise RuntimeError("no click found while turning back: thread geometry does not engage")
    return float(A[i])


@dataclass
class RunResult:
    t: np.ndarray                  # s
    angle: np.ndarray              # rad, turned since the start
    torque: np.ndarray             # N m, drive-line torque (+ tightens)
    depth: np.ndarray              # m, tip depth below the mouth
    seated: bool
    seat_angle: float              # rad, angle at which the leg seated (nan if not)
    seat_time: float               # s
    max_pen: float                 # m, deepest contact penetration seen


def _start(rig: Rig, start_deg: float):
    m = rig.model
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[rig.ids["turn"]]] = rig.click_yaw - math.radians(start_deg)
    mujoco.mj_forward(m, d)
    return d


def _depth(rig, d):
    zs = d.site_xmat[rig.ids["mouth"]].reshape(3, 3)[:, 2]
    return float((d.site_xpos[rig.ids["tip"]] - d.site_xpos[rig.ids["mouth"]]) @ zs)


def _simulate(rig: Rig, d, axial_load, t_max, log_hz, ctrl_fn, seat_tol, stall_s=1.0, after_seat_s=0.25,
              torque_stop=math.inf):
    m, ids = rig.model, rig.ids
    qa = m.jnt_qposadr[ids["turn"]]
    a0 = d.qpos[qa]
    zs = d.xmat[ids["sock"]].reshape(3, 3)[:, 2]
    push = (axial_load - rig.params["mass_leg"] * G) * zs      # gravity already supplies the leg weight
    every = max(1, int(round(1 / (log_hz * m.opt.timestep))))
    log_hz = 1 / (every * m.opt.timestep)
    T, A, Q, Z = [], [], [], []
    seat_t, seat_a, max_pen, hold = math.nan, math.nan, 0.0, 0
    q_f, over = 0.0, 0.0
    for i in range(int(round(t_max / m.opt.timestep))):
        d.xfrc_applied[ids["leg"], :3] = push
        ctrl_fn(d)
        mujoco.mj_step(m, d)
        q_f += (d.actuator_force.sum() - q_f) * m.opt.timestep / 0.02      # 20 ms low-pass, like a sensor
        over = over + m.opt.timestep if q_f > torque_stop else 0.0
        if over > 0.05:
            break                                           # the driver's clutch / the operator stops
        if d.ncon:
            max_pen = max(max_pen, -float(d.contact.dist[:d.ncon].min()))
        if i % every == 0:
            dep = _depth(rig, d)
            T.append(d.time); A.append(d.qpos[qa] - a0); Q.append(d.actuator_force.sum()); Z.append(dep)
            if math.isnan(seat_t) and dep > rig.tip_seat - seat_tol:
                seat_t, seat_a = d.time, d.qpos[qa] - a0
            turned = abs(A[-1])
            if turned > 2 * math.pi * (rig.params["stub_len"] / rig.params["pitch"] + 3):
                break                                       # spun far past the thread: ridges skipping
            n_st = int(stall_s * log_hz)
            if math.isnan(seat_t) and len(A) > n_st and abs(A[-1] - A[-1 - n_st]) < math.radians(5):
                break                                       # stalled before the seat
            if not math.isnan(seat_t):
                hold += 1
                if hold * every * m.opt.timestep > after_seat_s:   # keep a little of the seat, then stop
                    break
    return RunResult(np.array(T), np.array(A), np.array(Q), np.array(Z), not math.isnan(seat_t), seat_a, seat_t, max_pen)


def torque_angle(rig: Rig, start_deg=0.0, axial_load=5.0, speed_rps=1.0, torque_stop=1.0, t_max=None, log_hz=200,
                 seat_tol=0.0005):
    """Turn at a constant speed (velocity servo) and log drive torque vs angle, as a torque driver
    does; stop when the torque passes torque_stop (clutch, or the operator at hand-tight)."""
    m, ids = rig.model, rig.ids
    d = _start(rig, start_deg)
    w = 2 * math.pi * speed_rps
    kv = 2.0                                     # N m s/rad: stiff enough to hold speed within a few %
    m.actuator_gainprm[ids["servo"], 0] = kv
    m.actuator_biasprm[ids["servo"], 2] = -kv
    m.actuator_forcerange[ids["servo"]] = [-max(3.0, 2 * torque_stop), max(3.0, 2 * torque_stop)] if math.isfinite(torque_stop) else [-3.0, 3.0]
    if t_max is None:
        t_max = (rig.params["travel"] / rig.params["pitch"] + 1.5 + start_deg / 360) / speed_rps + 0.5

    def ctrl(d):
        d.ctrl[ids["servo"]] = w * min(1.0, d.time / RAMP_S)
        d.ctrl[ids["motor"]] = 0.0
    return _simulate(rig, d, axial_load, t_max, log_hz, ctrl, seat_tol, after_seat_s=math.inf, torque_stop=torque_stop)


def spin(rig: Rig, start_deg=0.0, axial_load=5.0, torque=0.1, t_max=8.0, log_hz=200, seat_tol=0.0005):
    """Constant drive torque (string + hanging mass on a spool); log angle and depth vs time."""
    m, ids = rig.model, rig.ids
    d = _start(rig, start_deg)
    m.actuator_gainprm[ids["servo"], 0] = 0.0
    m.actuator_biasprm[ids["servo"], 2] = 0.0

    def ctrl(d):
        d.ctrl[ids["servo"]] = 0.0
        d.ctrl[ids["motor"]] = torque
    r = _simulate(rig, d, axial_load, t_max, log_hz, ctrl, seat_tol, after_seat_s=1.0)
    r.torque = np.full_like(r.t, torque)
    return r


def helical_frictionloss(running_torque, speed_rps, damping=0.002):
    """Helical mode: the follower hinge's frictionloss that gives the measured running torque
    at the measured speed (its damping, 0.002 N m s/rad in asset.py, takes the rest)."""
    return max(0.0, float(running_torque) - damping * 2 * math.pi * speed_rps)
