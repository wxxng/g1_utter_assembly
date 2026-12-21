"""Generic switched couplings for furniture joints: screw threads and press-fit (snap) joints.

This generalises the helical primitive mode of fad_sim/thread/helical.py (UTTER only: sockets on the top, legs as
the only male parts) to any host body and any male part, so that one mechanism covers the MAMMUT joints:

  screw   double-ended screw into a leg, then leg + screw into the top (MAMMUT tables)
  press   leg pushed into a seat socket until it clicks (MAMMUT stool), leg pushed in and hammered home
          (MAMMUT chair), backrest slid into the seat slots (MAMMUT chair), foot cap pushed onto a leg

Per socket the host carries a follower: a slide link and a hinge link along the socket axis (+z of the socket
frame, into the socket), in the host's articulation. A thin disc on the slide link (the lip) sits LIP_DEPTH inside
the mouth and blocks the male tip until the coupling catches. Each male candidate has a tip frame on its body: at the
tip, +z pointing into the socket when inserted. States of a socket:

  free     slide parked at 0 (joint equality); the male touches the socket only through contact.
  catch    the tip rests in the mouth (depth CATCH["min_depth"]..CATCH["max_depth"]), coaxial within
           CATCH["max_tilt_deg"] and CATCH["max_offset"], and
             screw: not turning out (spin > CATCH["min_spin"])
             press: if the socket is keyed, the tip yaw is within key_deg of the key (mod 360 / key_nfold)
           -> the male is welded to the hinge link at its current pose, the follower moves RETREAT deeper so the lip
           clears the tip, and
             screw: thread equality slide = pitch / 2pi * hinge on, park off
             press: park off; the hinge stays parked at 0 (keyed parts do not turn in the socket) and the slide
                    resists with frictionloss press_force [N] (press_force2 past stage_depth, for a hammered joint)
           While engaged the weld pose is drawn onto the socket axis (and onto the key, if keyed) by ALIGN per update,
           as a chamfer would do. The catch window (1.5 mm, 3 deg) is wider than the bore clearance (0.5 mm), so a male
           held at its catch error would jam against the bore.
  seat     the slide limit [0, depth] stops the male at the seat.
             press + click: at depth - CLICK_TOL the lock equality slide = depth switches on and stays on.
  release  screw: turned back out to the mouth -> free.  press without click: pulled back to the mouth -> free.
           The socket then re-arms only after the tip has left the mouth by REARM_DIST (no catch / release chatter).

Run-time changes are direct writes into MJWarp arrays from one Warp kernel (as fad_sim/thread/helical.py; see
docs/decisions/004): eq_active, the weld relpose in eq_data, dof_frictionloss, and the follower joint_q / joint_qd of
the Newton State. A tip that is engaged in one socket cannot catch in another; a part with two tips (the double-ended
screw) can be engaged at both ends at once.

    builder = newton.ModelBuilder(); ensure_mujoco_attributes(builder)
    cb = CouplingBuilder(builder)
    host = builder.add_link(...); jf = builder.add_joint_free(host)
    joints = cb.add_socket(SocketSpec("leg0", host, X_host_world, X_sock, kind="press", depth=0.03, press_force=40))
    builder.add_articulation([jf] + joints)
    cb.add_tip("leg0", male_body, X_tip)          # male candidates, after the male body exists
    meta = cb.meta                                   # keep with the asset handles
    ... replicate, finalize, solver = make_solver(model)
    coupling = Coupling(model, solver, meta, nb_world=template.body_count, nworld=n)
    every few steps: coupling.update(state)          (before solver.step)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton
from newton._src.solvers.mujoco.equality import _add_equality_constraint  # no public API in newton 1.6.1 (decision 004)

from ..assets.utter import mj_attrs, shape_cfg

LIP_BIT = 16               # lip discs collide only with geoms carrying this bit (the male tips)
LIP_DEPTH = 0.001          # lip face below the socket mouth [m], follower at slide 0
LIP_T = 0.001              # lip disc thickness [m]
RETREAT = 0.001            # the follower moves this much deeper at catch, so the lip clears the tip [m]
RELEASE_SLIDE = 0.0002     # backed out to here and moving out -> free
REARM_DIST = wp.constant(0.002)        # after a release, the socket catches again only once the tip was this far out of the mouth
CLICK_TOL = 0.0005         # press + click: lock when the slide is this close to the seat [m]
CATCH = dict(min_depth=0.0, max_depth=LIP_DEPTH + 0.0005, max_tilt_deg=3.0, max_offset=0.0015, min_spin=-0.5)
# A press push (tens of N) compresses the parked lip further than a screw push (2 N): wider catch window.
PRESS_MAX_DEPTH = LIP_DEPTH + 0.002
# Frictionloss is a soft constraint in MuJoCo and creeps under a steady load below it with the default dof solref
# (0.02, 1). Press slides get a stiff one so a push below press_force holds (toy test: 20 N vs 40 N).
PRESS_DOF_SOLREF = (0.002, 1.0)
PRESS_DOF_SOLIMP = (0.999, 0.9999, 0.001, 0.5, 2.0)
FOLLOWER_MASS = 0.01       # per link [kg]
FOLLOWER_I = 1.0e-5
# Slide armature [kg]. Stiffens the soft park / thread / lock equalities (fad_sim/assets/utter.py). For a screw it adds
# only armature * (pitch / 2pi)^2 to the turning inertia. A press joint moves along the axis, so it gets a small one.
SLIDE_ARMATURE = dict(screw=1.0, press=0.05)
HINGE_ARMATURE = 1.0e-4
SLIDE_DAMPING = dict(screw=0.5, press=2.0)
HINGE_DAMPING = 0.002
HINGE_FRICTION = 0.03      # screw: thread friction [N m] on the hinge (UTTER value, not measured)
EQ_SOLREF = (0.002, 1.0)
LIMIT_SOLREF = (0.002, 1.0)
EQ_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)
KIND = dict(screw=0, press=1)
ALIGN = 0.03               # part of the catch error (offset, tilt, key yaw) taken out per update: 33 ms at 1 kHz
NPAR = 11                  # slot_par columns, see Coupling.__init__

vec11 = wp.types.vector(length=11, dtype=wp.float32)


@dataclass
class SocketSpec:
    """One coupling socket. xform: socket frame in the host body frame, at the mouth, +z into the socket."""
    name: str
    host: int
    host_world: wp.transform        # host body pose at build time (follower links start there)
    xform: wp.transform
    kind: str = "press"             # "screw" | "press"
    depth: float = 0.02             # slide travel from catch to seat [m] (tip depth at seat = depth + LIP_DEPTH - RETREAT)
    pitch: float = 0.0              # screw lead [m / turn], right-hand
    press_force: float = 0.0        # press: slide frictionloss [N] (force to push the part in)
    press_force2: float | None = None   # press: frictionloss past stage_depth (hammered joints); None = press_force
    stage_depth: float = 1.0        # slide where press_force2 takes over [m]
    click: bool = True              # press: lock at the seat, no release
    key_deg: float | None = None    # press: catch yaw window about the key [deg]; None = any yaw
    key_nfold: int = 1              # press: key symmetry (2: the part fits at key and key + 180 deg)
    key0_deg: float = 0.0           # press: key yaw of the tip x axis in the socket frame [deg]
    lip_r: float = 0.006            # lip disc radius [m]: smaller than the tip, so a tilted tip within CATCH clears it
    thread_friction: float = HINGE_FRICTION   # screw: friction torque on the hinge [N m]


@dataclass
class CouplingMeta:
    sockets: list = field(default_factory=list)      # SocketSpec
    followers: dict = field(default_factory=dict)    # name -> (slide body, hinge body, slide joint, hinge joint)
    eqs: dict = field(default_factory=dict)          # name -> dict(thread, park, park_hinge, lock) Newton eq ids (or -1)
    tips: dict = field(default_factory=dict)         # name -> list of (male body, tip xform, tip id, weld eq id)
    tip_names: list = field(default_factory=list)    # tip id -> "body:label"
    lips: dict = field(default_factory=dict)         # name -> shape id


class CouplingBuilder:
    def __init__(self, builder: newton.ModelBuilder, label_prefix: str = ""):
        self.b = builder
        self.meta = CouplingMeta()
        self.L = lambda s: label_prefix + s

    def add_socket(self, s: SocketSpec) -> list[int]:
        """Add the follower links, lip and equalities of socket s. Returns the follower joints, to be put in the
        host's articulation together with the host's own joint."""
        b, L = self.b, self.L
        I = wp.mat33(*np.diag([FOLLOWER_I] * 3).flatten())
        Xw = s.host_world * s.xform
        sl = b.add_link(xform=Xw, mass=FOLLOWER_MASS, inertia=I, label=L(f"{s.name}_slider"), lock_inertia=True)
        hi = b.add_link(xform=Xw, mass=FOLLOWER_MASS, inertia=I, label=L(f"{s.name}_follower"), lock_inertia=True)
        js = b.add_joint_prismatic(s.host, sl, parent_xform=s.xform, axis=(0.0, 0.0, 1.0), limit_lower=0.0,
                                   limit_upper=s.depth, damping=SLIDE_DAMPING[s.kind], armature=SLIDE_ARMATURE[s.kind],
                                   friction=s.press_force if s.kind == "press" else 0.0, target_ke=0.0, target_kd=0.0,
                                   label=L(f"{s.name}_slide"))
        jh = b.add_joint_revolute(sl, hi, axis=(0.0, 0.0, 1.0), damping=HINGE_DAMPING, target_ke=0.0, target_kd=0.0,
                                  friction=s.thread_friction if s.kind == "screw" else 0.0, armature=HINGE_ARMATURE,
                                  label=L(f"{s.name}_hinge"))
        self.meta.followers[s.name] = (sl, hi, js, jh)
        self.meta.lips[s.name] = b.add_shape_cylinder(
            sl, xform=wp.transform(wp.vec3(0.0, 0.0, LIP_DEPTH + LIP_T / 2), wp.quat_identity()), radius=s.lip_r,
            half_height=LIP_T / 2, cfg=shape_cfg(b), label=L(f"{s.name}_lip"),
            custom_attributes=mj_attrs(contype=LIP_BIT, conaffinity=LIP_BIT, group=3))
        attr = {"mujoco:eq_solref": wp.vec2(*EQ_SOLREF), "mujoco:eq_solimp": wp.types.vector(5, float)(*EQ_SOLIMP)}
        J = newton.solvers.SolverMuJoCo.EqType.JOINT
        eq = dict(thread=-1, lock=-1)
        # joint equalities joint1 = poly(joint2), relative to qpos0 (0 for both follower joints)
        eq["park"] = _add_equality_constraint(b, J, joint1=js, joint2=jh, polycoef=[0.0] * 5, enabled=True,
                                              label=L(f"{s.name}_park"), custom_attributes=attr)
        if s.kind == "screw":
            eq["thread"] = _add_equality_constraint(b, J, joint1=js, joint2=jh, polycoef=[0.0, s.pitch / (2 * math.pi), 0.0, 0.0, 0.0],
                                                    enabled=False, label=L(f"{s.name}_thread"), custom_attributes=attr)
            eq["park_hinge"] = -1
        else:
            eq["park_hinge"] = _add_equality_constraint(b, J, joint1=jh, joint2=js, polycoef=[0.0] * 5, enabled=True,
                                                        label=L(f"{s.name}_key"), custom_attributes=attr)
            if s.click:
                eq["lock"] = _add_equality_constraint(b, J, joint1=js, joint2=jh, polycoef=[s.depth, 0.0, 0.0, 0.0, 0.0],
                                                      enabled=False, label=L(f"{s.name}_lock"), custom_attributes=attr)
        self.meta.eqs[s.name] = eq
        self.meta.sockets.append(s)
        self.meta.tips.setdefault(s.name, [])
        return [js, jh]

    def tip_id(self, body: int, label: str) -> int:
        key = f"{body}:{label}"
        if key not in self.meta.tip_names:
            self.meta.tip_names.append(key)
        return self.meta.tip_names.index(key)

    def add_tip(self, socket: str, body: int, tip: wp.transform, label: str = "tip"):
        """Male candidate for `socket`: tip frame `tip` on `body`. The same (body, label) is one tip in every socket."""
        _, hi, _, _ = self.meta.followers[socket]
        weld = _add_equality_constraint(self.b, newton.solvers.SolverMuJoCo.EqType.WELD, body1=hi, body2=body, enabled=False,
                                        label=self.L(f"{socket}_weld_{body}_{label}"),
                                        custom_attributes={"mujoco:eq_solref": wp.vec2(*EQ_SOLREF),
                                                           "mujoco:eq_solimp": wp.types.vector(5, float)(*EQ_SOLIMP)})
        self.meta.tips[socket].append((body, tip, self.tip_id(body, label), weld))


@wp.func
def wrap_pi(a: float):
    return a - 2.0 * wp.pi * wp.floor((a + wp.pi) / (2.0 * wp.pi))


@wp.kernel
def coupling_kernel(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                    joint_q: wp.array[float], joint_qd: wp.array[float],
                    slot_host: wp.array[wp.int32], slot_sock: wp.array[wp.transform], slot_world: wp.array[wp.int32],
                    slot_kind: wp.array[wp.int32], slot_q: wp.array2d[wp.int32], slot_eq: wp.array2d[wp.int32],
                    slot_par: wp.array2d[float],
                    slot_male: wp.array2d[wp.int32], slot_tip: wp.array2d[wp.transform], slot_weld: wp.array2d[wp.int32],
                    slot_tip_id: wp.array2d[wp.int32],
                    gate: wp.vec4, gate2: wp.vec4, body_mass: wp.array[float], press_inertia: float, align: float,
                    eq_active: wp.array2d[bool], eq_data: wp.array2d[vec11], frictionloss: wp.array2d[float],
                    fl_world: int,
                    engaged: wp.array[wp.int32], locked: wp.array[wp.int32], tip_busy: wp.array2d[wp.int32],
                    n_catch: wp.array[wp.int32], armed: wp.array[wp.int32]):
    """One thread per (world, socket) slot.
    gate = (min_depth, max_depth, cos_max_tilt, max_offset), gate2 = (min_spin, release slide, retreat, lip depth).
    slot_q = (slide q, hinge q, slide qd, hinge qd); slot_eq = (thread, park, park_hinge, lock) MJWarp ids or -1.
    slot_par = (depth, k_lead, key window [rad] (<0: none), key period [rad], key0 [rad], click, press_force,
                press_force2, stage_depth, slide dof, max catch depth)."""
    s = wp.tid()
    w = slot_world[s]
    hb = slot_host[s]
    X_s = body_q[hb] * slot_sock[s]
    ps = wp.transform_get_translation(X_s)
    qs = wp.transform_get_rotation(X_s)
    zs = wp.quat_rotate(qs, wp.vec3(0.0, 0.0, 1.0))
    qsl = slot_q[s, 0]
    qhi = slot_q[s, 1]
    dsl = slot_q[s, 2]
    dhi = slot_q[s, 3]
    kind = slot_kind[s]
    depth = slot_par[s, 0]
    e = engaged[s]
    if e >= 0:
        # draw the weld pose toward the aligned one: tip on the hinge axis, no tilt, keyed parts at the key yaw
        wa = slot_weld[s, e]
        d = eq_data[w, wa]
        q_tip = wp.quat(d[7], d[8], d[9], d[6]) * wp.transform_get_rotation(slot_tip[s, e])      # tip in the hinge frame
        tw = wp.quat(0.0, 0.0, q_tip[2], q_tip[3])
        if q_tip[2] * q_tip[2] + q_tip[3] * q_tip[3] > 1.0e-6:
            tw = wp.normalize(tw)
        if kind == 1 and slot_par[s, 2] >= 0.0:
            ang = 2.0 * wp.atan2(tw[2], tw[3]) - slot_par[s, 4]
            tw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0),
                                         slot_par[s, 4] + slot_par[s, 3] * wp.floor(ang / slot_par[s, 3] + 0.5))
        goal = wp.transform(wp.vec3(0.0), tw) * wp.transform_inverse(slot_tip[s, e])
        gp = wp.transform_get_translation(goal)
        gq = wp.transform_get_rotation(goal)
        q0 = wp.quat(d[7], d[8], d[9], d[6])
        if wp.dot(q0, gq) < 0.0:
            gq = -gq
        # the error is at most a few degrees, so a normalised lerp is enough
        nq = wp.normalize(q0 * (1.0 - align) + gq * align)
        np_ = wp.vec3(d[3], d[4], d[5]) * (1.0 - align) + gp * align
        eq_data[w, wa] = vec11(0.0, 0.0, 0.0, np_[0], np_[1], np_[2], nq[3], nq[0], nq[1], nq[2], 1.0)
        if kind == 1:
            dof = int(slot_par[s, 9])
            fw = w * fl_world
            if joint_q[qsl] < slot_par[s, 8]:
                frictionloss[fw, dof] = slot_par[s, 6]
            else:
                frictionloss[fw, dof] = slot_par[s, 7]
            if locked[s] != 0:
                return
            if slot_par[s, 5] > 0.5 and joint_q[qsl] > depth - 0.0005:      # click: lock at the seat for good
                eq_active[w, slot_eq[s, 3]] = True
                locked[s] = 1
                return
            release = joint_q[qsl] < gate2[1] and joint_qd[dsl] < 0.0 and slot_par[s, 5] < 0.5
        else:
            # only while turning out: a screw that slows down right after the catch must stay caught
            release = joint_q[qsl] < gate2[1] and joint_qd[dhi] < -0.1
        if release:
            eq_active[w, slot_weld[s, e]] = False
            if slot_eq[s, 0] >= 0:
                eq_active[w, slot_eq[s, 0]] = False
            eq_active[w, slot_eq[s, 1]] = True
            joint_q[qsl] = 0.0
            joint_qd[dsl] = 0.0
            tip_busy[w, slot_tip_id[s, e]] = 0
            engaged[s] = -1
            armed[s] = 0
        return
    om_h = wp.spatial_bottom(body_qd[hb])
    v_h = wp.spatial_top(body_qd[hb])
    nm = slot_male.shape[1]
    if armed[s] == 0:
        # after a release the socket re-arms only once every candidate tip has left the mouth
        near = int(0)
        for i in range(nm):
            mb = slot_male[s, i]
            if mb >= 0:
                pt = wp.quat_rotate_inv(qs, wp.transform_get_translation(body_q[mb] * slot_tip[s, i]) - ps)
                if pt[2] > -REARM_DIST:
                    near = 1
        if near == 0:
            armed[s] = 1
        return
    for i in range(nm):
        mb = slot_male[s, i]
        if mb < 0:
            continue
        if tip_busy[w, slot_tip_id[s, i]] != 0:
            continue
        X_t = body_q[mb] * slot_tip[s, i]
        qt = wp.transform_get_rotation(X_t)
        tip = wp.transform_get_translation(X_t)
        p = wp.quat_rotate_inv(qs, tip - ps)
        zt = wp.quat_rotate(qt, wp.vec3(0.0, 0.0, 1.0))
        off = wp.sqrt(p[0] * p[0] + p[1] * p[1])
        om_m = wp.spatial_bottom(body_qd[mb])
        spin = wp.dot(zs, om_m - om_h)
        ok = p[2] >= gate[0] and p[2] <= slot_par[s, 10] and wp.dot(zs, zt) > gate[2] and off < gate[3]
        if kind == 0:
            ok = ok and spin > gate2[0]
        else:
            if slot_par[s, 2] >= 0.0:
                xt = wp.quat_rotate_inv(qs, wp.quat_rotate(qt, wp.vec3(1.0, 0.0, 0.0)))
                psi = wp.atan2(xt[1], xt[0]) - slot_par[s, 4]
                per = slot_par[s, 3]
                err = psi - per * wp.floor((psi + 0.5 * per) / per)
                ok = ok and wp.abs(err) < slot_par[s, 2]
        if not ok:
            continue
        s0 = wp.min(wp.max(p[2] - gate2[3] + gate2[2], 0.0), depth)
        h0 = float(0.0)
        if kind == 0:
            h0 = s0 / slot_par[s, 1]
        joint_q[qsl] = s0
        joint_q[qhi] = h0
        # follower velocity: the male's axial speed (and spin for a screw) relative to the host
        com_m = wp.transform_get_translation(body_q[mb])
        v_tip = wp.spatial_top(body_qd[mb]) + wp.cross(om_m, tip - com_m)
        com_h = wp.transform_get_translation(body_q[hb])
        v_rel = wp.dot(zs, v_tip - (v_h + wp.cross(om_h, tip - com_h)))
        if kind == 0:
            joint_qd[dhi] = spin
            joint_qd[dsl] = slot_par[s, 1] * spin
        else:
            joint_qd[dhi] = 0.0
            # the follower starts at rest: share the male's momentum, or a 10 g cap would throw the 70 g slide home
            mm = body_mass[mb]
            joint_qd[dsl] = wp.max(v_rel, 0.0) * mm / (mm + press_inertia)
        X_f = X_s * wp.transform(wp.vec3(0.0, 0.0, s0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), h0))
        rel = wp.transform_inverse(X_f) * body_q[mb]
        rp = wp.transform_get_translation(rel)
        rq = wp.transform_get_rotation(rel)            # warp (x, y, z, w) -> MuJoCo (w, x, y, z)
        we = slot_weld[s, i]
        eq_data[w, we] = vec11(0.0, 0.0, 0.0, rp[0], rp[1], rp[2], rq[3], rq[0], rq[1], rq[2], 1.0)
        eq_active[w, we] = True
        if slot_eq[s, 0] >= 0:
            eq_active[w, slot_eq[s, 0]] = True
        eq_active[w, slot_eq[s, 1]] = False
        engaged[s] = i
        tip_busy[w, slot_tip_id[s, i]] = 1
        n_catch[s] = n_catch[s] + 1
        return


class Coupling:
    """Catch / seat / release logic for every socket of a replicated model built with CouplingBuilder.

    nb_world: bodies per world (template body count before replicate()). Slot order: world-major, sockets in
    meta.sockets order; self.index[(w, name)] is the slot of socket `name` in world w."""

    def __init__(self, model: newton.Model, solver, meta: CouplingMeta, nb_world: int, nworld: int, catch: dict | None = None,
                 align: float = ALIGN):
        self.align = align
        self.model, self.solver, self.meta = model, solver, meta
        c = dict(CATCH, **(catch or {}))
        self.catch = c
        dev = model.device
        m2n = solver.mjc_eq_to_newton_eq.numpy()[0]
        n2m = {int(n): i for i, n in enumerate(m2n) if n >= 0}
        find = lambda e: -1 if e < 0 else n2m[e]
        jq_start = model.joint_q_start.numpy()
        jqd_start = model.joint_qd_start.numpy()
        nj_world = model.joint_count // nworld
        # dof of each follower slide in MuJoCo numbering (frictionloss is written there)
        j2dof = self._mj_dofs(solver, model)
        nl = max([len(t) for t in meta.tips.values()] + [1])
        host, sock, world, kind, qidx, eqs, par, male, tip, weld, tid = ([] for _ in range(11))
        self.index = {}
        for w in range(nworld):
            for s in meta.sockets:
                sl, hi, js, jh = meta.followers[s.name]
                gsl, ghi = w * nj_world + js, w * nj_world + jh
                self.index[(w, s.name)] = len(host)
                host.append(w * nb_world + s.host); sock.append(s.xform); world.append(w); kind.append(KIND[s.kind])
                qidx.append([jq_start[gsl], jq_start[ghi], jqd_start[gsl], jqd_start[ghi]])
                e = meta.eqs[s.name]
                eqs.append([find(e["thread"]), find(e["park"]), find(e["park_hinge"]), find(e["lock"])])
                per = 2 * math.pi / max(1, s.key_nfold)
                par.append([s.depth, s.pitch / (2 * math.pi) if s.kind == "screw" else 0.0,
                            math.radians(s.key_deg) if s.key_deg is not None else -1.0, per, math.radians(s.key0_deg),
                            1.0 if (s.kind == "press" and s.click) else 0.0, s.press_force,
                            s.press_force if s.press_force2 is None else s.press_force2, s.stage_depth, j2dof[js],
                            c["max_depth"] if s.kind == "screw" else c.get("press_max_depth", PRESS_MAX_DEPTH)])
                ts = meta.tips[s.name]
                male.append([w * nb_world + t[0] for t in ts] + [-1] * (nl - len(ts)))
                tip.append([t[1] for t in ts] + [wp.transform_identity()] * (nl - len(ts)))
                weld.append([find(t[3]) for t in ts] + [-1] * (nl - len(ts)))
                tid.append([t[2] for t in ts] + [0] * (nl - len(ts)))
        i32 = lambda a: wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=dev)
        self.n = len(host)
        self.nworld = nworld
        self.slot_host, self.slot_world, self.slot_kind = i32(host), i32(world), i32(kind)
        self.slot_sock = wp.array(sock, dtype=wp.transform, device=dev)
        self.slot_q, self.slot_eq = i32(qidx), i32(eqs)
        self.slot_par = wp.array(np.asarray(par, np.float32), dtype=float, device=dev)
        self.slot_male, self.slot_weld, self.slot_tip_id = i32(male), i32(weld), i32(tid)
        self.slot_tip = wp.array(np.asarray([[list(t) for t in row] for row in tip], np.float32), dtype=wp.transform, device=dev)
        self.engaged = wp.full(self.n, -1, dtype=wp.int32, device=dev)
        self.locked = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self.tip_busy = wp.zeros((nworld, max(1, len(meta.tip_names))), dtype=wp.int32, device=dev)
        self.n_catch = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self.armed = wp.ones(self.n, dtype=wp.int32, device=dev)
        self.gate = wp.vec4(c["min_depth"], c["max_depth"], math.cos(math.radians(c["max_tilt_deg"])), c["max_offset"])
        self.gate2 = wp.vec4(c["min_spin"], RELEASE_SLIDE, RETREAT, LIP_DEPTH)
        # stiff equalities, per world
        all_eq = [find(v) for e in meta.eqs.values() for v in e.values() if v >= 0] + \
                 [find(t[3]) for ts in meta.tips.values() for t in ts]
        mw = solver.mjw_model
        esr, esi = mw.eq_solref.numpy(), mw.eq_solimp.numpy()
        for i in all_eq:
            esr[..., i, :] = EQ_SOLREF
            esi[..., i, :] = EQ_SOLIMP
        mw.eq_solref.assign(esr)
        mw.eq_solimp.assign(esi)
        dsr, dsi = mw.dof_solref.numpy(), mw.dof_solimp.numpy()
        for sp in meta.sockets:
            if sp.kind == "press":
                dof = j2dof[meta.followers[sp.name][2]]
                dsr[..., dof, :] = PRESS_DOF_SOLREF
                dsi[..., dof, :] = PRESS_DOF_SOLIMP
        mw.dof_solref.assign(dsr)
        mw.dof_solimp.assign(dsi)
        # stiff slide limits: a hand torque of 0.3 N m through a 3 mm lead pushes the seat with ~600 N
        mj2n = solver.mjc_jnt_to_newton_jnt.numpy()[0]
        n2mj = {int(n): i for i, n in enumerate(mj2n) if n >= 0}
        jsr = mw.jnt_solref.numpy()
        for sp in meta.sockets:
            jsr[..., n2mj[meta.followers[sp.name][2]], :] = LIMIT_SOLREF
        mw.jnt_solref.assign(jsr)
        # per-world frictionloss (a hammered joint changes it at stage_depth): expand the dof array to nworld rows
        fl = mw.dof_frictionloss
        if fl.shape[0] != nworld:
            mw.dof_frictionloss = wp.array(np.repeat(fl.numpy()[:1], nworld, axis=0), dtype=float, device=dev)
        self.fl_world = 1

    @staticmethod
    def _mj_dofs(solver, model) -> dict:
        """Newton joint (template, world 0) -> MuJoCo dof address of its first dof."""
        mjm = solver.mj_model
        out = {}
        m2n = solver.mjc_jnt_to_newton_jnt.numpy()[0] if hasattr(solver, "mjc_jnt_to_newton_jnt") else None
        if m2n is None:
            raise RuntimeError("solver has no MuJoCo -> Newton joint map")
        for j_mj, j_nt in enumerate(m2n):
            if j_nt >= 0:
                out[int(j_nt)] = int(mjm.jnt_dofadr[j_mj])
        return out

    def update(self, state: newton.State):
        d, m = self.solver.mjw_data, self.solver.mjw_model
        wp.launch(coupling_kernel, dim=self.n, device=self.model.device,
                  inputs=[state.body_q, state.body_qd, state.joint_q, state.joint_qd, self.slot_host, self.slot_sock,
                          self.slot_world, self.slot_kind, self.slot_q, self.slot_eq, self.slot_par, self.slot_male,
                          self.slot_tip, self.slot_weld, self.slot_tip_id, self.gate, self.gate2,
                          self.model.body_mass, SLIDE_ARMATURE["press"] + 2 * FOLLOWER_MASS, self.align, d.eq_active, m.eq_data,
                          m.dof_frictionloss, self.fl_world, self.engaged, self.locked, self.tip_busy, self.n_catch,
                          self.armed])

    def slide(self, state: newton.State) -> np.ndarray:
        """Slide of every slot [m] (0 = parked / at the catch, depth = seated)."""
        return state.joint_q.numpy()[self.slot_q.numpy()[:, 0]]

    def status(self) -> dict:
        return dict(engaged=self.engaged.numpy(), locked=self.locked.numpy(), n_catch=self.n_catch.numpy())


def seat_parts(model: newton.Model, state: newton.State, coupling: Coupling, seats, *, fk: bool = True):
    """Put parts seated in sockets (host side, before stepping), one entry after the other. Entry
    (world, socket name, tip index[, move]): move "male" (default) puts the male body so that its tip sits at the seat
    depth (press: yaw 0, the key yaw; screw: the yaw the thread gives at the seat); move "host" puts the host body
    instead (for chains: a screw seated in the top first, then the leg moved onto the screw). The follower is set to
    the seat and the coupling to engaged (press + click: locked; screw: thread on). Used for assembled and partially
    assembled start states. Moved bodies must have a free joint. Writes state.joint_q and model.joint_q, runs FK."""
    meta = coupling.meta
    solver = coupling.solver
    nbw = model.body_count // coupling.nworld
    jqs = model.joint_q_start.numpy()
    jch = model.joint_child.numpy()
    ea = solver.mjw_data.eq_active.numpy()
    ed = solver.mjw_model.eq_data.numpy()
    eng, lck, busy = coupling.engaged.numpy(), coupling.locked.numpy(), coupling.tip_busy.numpy()
    sq, se, sp = coupling.slot_q.numpy(), coupling.slot_eq.numpy(), coupling.slot_par.numpy()
    sw = coupling.slot_weld.numpy()
    X = lambda r: wp.transform(wp.vec3(*map(float, r[:3])), wp.quat(*map(float, r[3:])))
    for entry in seats:
        w, name, i = entry[:3]
        move = entry[3] if len(entry) > 3 else "male"
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        bq = state.body_q.numpy()
        jq = state.joint_q.numpy()
        s = coupling.index[(w, name)]
        spec = next(x for x in meta.sockets if x.name == name)
        body, tip, tid, _ = meta.tips[name][i]
        depth = spec.depth
        h0 = depth / sp[s, 1] if spec.kind == "screw" else 0.0
        X_seat = wp.transform(wp.vec3(0.0, 0.0, depth), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(h0)))
        if move == "male":
            X_f = X(bq[w * nbw + spec.host]) * spec.xform * X_seat
            X_new, moved = X_f * wp.transform_inverse(tip), w * nbw + body
        else:
            X_f = X(bq[w * nbw + body]) * tip
            X_new, moved = X_f * wp.transform_inverse(X_seat) * wp.transform_inverse(spec.xform), w * nbw + spec.host
        jnt = int(np.flatnonzero(jch == moved)[0])
        jq[jqs[jnt]:jqs[jnt] + 7] = [*X_new.p, *X_new.q]
        jq[sq[s, 0]] = depth
        jq[sq[s, 1]] = h0
        state.joint_q.assign(jq)
        rel = wp.transform_inverse(tip)
        ed[w, sw[s, i]] = [0, 0, 0, *rel.p, rel.q[3], rel.q[0], rel.q[1], rel.q[2], 1.0]
        ea[w, sw[s, i]] = True
        ea[w, se[s, 1]] = False
        if spec.kind == "screw":
            ea[w, se[s, 0]] = True
        elif spec.click:
            ea[w, se[s, 3]] = True
            lck[s] = 1
        eng[s] = i
        busy[w, tid] = 1
    model.joint_q.assign(state.joint_q)
    if fk:
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.mjw_data.eq_active.assign(ea)
    solver.mjw_model.eq_data.assign(ed)
    coupling.engaged.assign(eng); coupling.locked.assign(lck); coupling.tip_busy.assign(busy)
