"""Helical ("primitive") thread mode for the Newton UTTER asset: an entry lip, a thread-phase gate and a screw joint.

No thread contact is computed. Per socket k the top carries a follower: a slide link and a hinge link
(fad_sim.assets.utter, followers=True). A leg goes through three states:

  free     the leg touches the socket only through contact. A thin disc on the slide link (the "lip") sits
           LIP_DEPTH inside the mouth and blocks the stub tip, as the first thread crest does: pushing alone
           does not insert a leg. While free, the slide is held at 0 by the "park" joint equality.
  catch    when the stub tip rests in the mouth (depth CATCH["min_depth"]..CATCH["max_depth"]), coaxial within
           CATCH["max_tilt_deg"] and CATCH["max_offset"], not turning out, and its yaw about the socket axis is
           within CATCH["phase_deg"] of the thread start for that depth, the leg is welded to the hinge link at
           its current pose, the park equality is switched off and the thread equality
           slide = pitch / 2pi * hinge is switched on. The follower is first moved RETREAT deeper, so the lip
           clears the tip by RETREAT and no longer touches the leg.
  release  turning the leg back out to the mouth (slide < RELEASE_SLIDE, turning out) drops the weld and the
           thread equality, and parks the follower again.

This follows the primitive models of Applied Intuition's "Primitive simulation models for contact-rich RL"
(nut threading: a switched mouth lip, a catch-phase window, then a coupled revolute + prismatic joint) on top of
the catch / weld / thread coupling of g1_utter/helical.py. What the blog post adds and g1_utter does not have:
the lip (g1_utter lets a misaligned stub slide into the bore) and the phase window (g1_utter catches at any yaw).

Phase. With the convex threads (fad_sim.thread.convex) the male and female ridges interleave when the leg yaw
psi relative to the socket and the tip depth d satisfy psi = 2 pi (d - stub_len) / pitch (mod 2 pi); a seated leg
(d = stub_len) sits at psi = 0; measured on the convex threads it seats at about +25 deg (PHASE_OFFSET_DEG). The
catch gate uses that relation plus the offset, so a leg seats at about the same yaw in both modes, and a reset state
or goal defined in one mode is valid in the other.

Catch window. CATCH is tighter than g1_utter's (6 deg, 2.5 mm): the convex threads jam at about 4 deg tilt or
2.4-2.9 mm lateral offset at the mouth (w1/g1-failure-analysis, b2e711c), so a leg that would jam on the convex
threads should not catch here.

Run-time changes are direct writes into MJWarp arrays from a Warp kernel (docs/decisions/004): eq_active
[world, eq], the weld relpose in eq_data[world, eq, 3:10], and the follower joint_q / joint_qd of the Newton
State (SolverMuJoCo copies State -> MJWarp at every step). The kernel is CUDA-graph capturable.

    builder = newton.ModelBuilder(); ensure_mujoco_attributes(builder)
    h = build_utter_helical(builder)
    ... replicate, finalize, solver = make_solver(model)   (fad_sim.thread.convex)
    coupling = HelicalCoupling(model, solver, h, nb_world, pairs)
    every few steps: coupling.update(state)          (before solver.step)
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton
from newton._src.solvers.mujoco.equality import _add_equality_constraint  # no public API in newton 1.6.1 (decision 004)

from ..assets.utter import (UtterHandles, add_utter, ensure_mujoco_attributes, load_params, mj_attrs, shape_cfg,
                            socket_local_xforms)

LIP_BIT = 16
LIP_DEPTH = 0.001          # lip face below the socket mouth [m], follower frame at slide 0
LIP_R = 0.008              # lip disc radius [m] (stub radius 14 mm): small, so a leg tilted within CATCH clears it
LIP_T = 0.001              # lip disc thickness [m]
RETREAT = 0.001            # the follower moves this much deeper at catch, so the lip clears the tip [m]
SEAT_GAP = 0.0001          # the slide limit stops the tip this short of stub_len, before the collar meets the boss [m]
RELEASE_SLIDE = 0.0002     # backed out to here and turning out -> free (hysteresis vs the catch slide >= 0)
# Seated yaw of the convex threads relative to the ideal interleave psi = 0 at d = stub_len: about +25 deg (CPU, hand
# drive, two start yaws, 2026-12-20; estimate). The phase gate adds it so both modes seat at the same yaw.
PHASE_OFFSET_DEG = 25.0
CATCH = dict(min_depth=0.0, max_depth=LIP_DEPTH + 0.0005, max_tilt_deg=3.0, max_offset=0.0015, phase_deg=12.0,
             min_spin=-0.5)
# Equality time constants [s] (MuJoCo raises them to 2 dt). The thread / park equalities act on the slide armature
# (fad_sim.assets.utter.FOLLOWER_SLIDE_ARMATURE). utter.xml's stiffness form (-1e7, -6000) let the slide give way
# 0.68 mm under 2 N on the 0.02 kg follower (MuJoCo CPU check, 2026-12-20).
THREAD_SOLREF = (0.002, 1.0)
WELD_SOLREF = (0.002, 1.0)
# Impedance. MuJoCo regularises an equality by R = (1 - d) / d * (sum of the inverse weights of its DOFs at qpos0),
# and the thread equality includes the hinge DOF (inverse weight 1 / 2e-5 kg m^2). With utter.xml's solimp
# (0.98 0.995) a 2 N push gives way about 2 mm along the axis; with d = 0.9999 about 0.04 mm.
EQ_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)

vec11 = wp.types.vector(length=11, dtype=wp.float32)


def slide_max(p: dict) -> float:
    """Slide at the seat: the tip is at depth slide + LIP_DEPTH - RETREAT once caught (see module doc)."""
    return p["stub_len"] - SEAT_GAP - LIP_DEPTH + RETREAT


def build_utter_helical(builder: newton.ModelBuilder | None = None, params: dict | None = None, *, ground=True,
                        label_prefix: str = "", legs=None, sockets=None, lip=True, **utter_kw) -> UtterHandles:
    """UTTER with socket followers, entry lips, one inactive weld per (socket, leg) pair and the thread / park
    joint equalities per socket. legs, sockets: pairs to couple (default all four of each).

    h.helical = dict(welds={(k, j): eq}, thread={k: eq}, park={k: eq}) holds Newton equality indices (per world)."""
    builder = builder or newton.ModelBuilder()
    ensure_mujoco_attributes(builder)
    p = dict(params or load_params())
    h = add_utter(builder, p, ground=ground, label_prefix=label_prefix, thread_bit=LIP_BIT if lip else 0,
                  followers=True, follower_slide_max=slide_max(p), **utter_kw)
    L = lambda s: label_prefix + s
    legs = range(len(h.legs)) if legs is None else legs
    sockets = range(len(h.followers)) if sockets is None else sockets
    hel = dict(welds={}, thread={}, park={})
    cfg = shape_cfg(builder)
    for k in range(len(h.followers)):      # every follower gets its park equality; welds only for the coupled pairs
        sl, hi, js, jh = h.followers[k]
        if lip and k in sockets:      # disc face at LIP_DEPTH; collides only with the stubs (LIP_BIT), not with the bore or the top
            h.shapes[f"lip{k}"] = builder.add_shape_cylinder(
                sl, xform=wp.transform(wp.vec3(0.0, 0.0, LIP_DEPTH + LIP_T / 2), wp.quat_identity()), radius=LIP_R,
                half_height=LIP_T / 2, cfg=cfg, label=L(f"lip{k}"),
                custom_attributes=mj_attrs(contype=LIP_BIT, conaffinity=LIP_BIT, group=3))
        # joint equalities joint1 = poly(joint2): thread slide = k_lead * hinge, park slide = 0
        eq_attr = {"mujoco:eq_solref": wp.vec2(*THREAD_SOLREF), "mujoco:eq_solimp": wp.types.vector(5, float)(*EQ_SOLIMP)}
        hel["thread"][k] = _add_equality_constraint(
            builder, newton.solvers.SolverMuJoCo.EqType.JOINT, joint1=js, joint2=jh,
            polycoef=[0.0, p["pitch"] / (2 * math.pi), 0.0, 0.0, 0.0], enabled=False, label=L(f"thread{k}"),
            custom_attributes=eq_attr)
        hel["park"][k] = _add_equality_constraint(
            builder, newton.solvers.SolverMuJoCo.EqType.JOINT, joint1=js, joint2=jh, polycoef=[0.0] * 5, enabled=True,
            label=L(f"park{k}"), custom_attributes=eq_attr)
        for j in (legs if k in sockets else ()):
            hel["welds"][(k, j)] = _add_equality_constraint(
                builder, newton.solvers.SolverMuJoCo.EqType.WELD, body1=hi, body2=h.legs[j], enabled=False,
                label=L(f"catch{k}_{j}"), custom_attributes={"mujoco:eq_solref": wp.vec2(*WELD_SOLREF),
                                   "mujoco:eq_solimp": wp.types.vector(5, float)(*EQ_SOLIMP)})
    h.helical = hel
    return h


@wp.func
def wrap_pi(a: float):
    return a - 2.0 * wp.pi * wp.floor((a + wp.pi) / (2.0 * wp.pi))


@wp.kernel
def helical_kernel(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector],
                   joint_q: wp.array[float], joint_qd: wp.array[float],
                   slot_top: wp.array[wp.int32], slot_sock: wp.array[wp.transform], slot_world: wp.array[wp.int32],
                   slot_q: wp.array2d[wp.int32], slot_eq: wp.array2d[wp.int32],
                   slot_legs: wp.array2d[wp.int32], slot_weld: wp.array2d[wp.int32], slot_leg_id: wp.array2d[wp.int32],
                   tip_local: wp.vec3, k_lead: float, stub_len: float, pitch: float,
                   gate: wp.vec4, gate2: wp.vec4,
                   eq_active: wp.array2d[bool], eq_data: wp.array2d[vec11], lip_depth: float, phase0: float,
                   engaged: wp.array[wp.int32], leg_busy: wp.array2d[wp.int32], n_catch: wp.array[wp.int32],
                   catch_yaw: wp.array[float]):
    """One thread per (world, socket) slot. gate = (min_depth, max_depth, cos_max_tilt, max_offset),
    gate2 = (phase window [rad] (<0: no phase gate), min_spin, release slide, retreat), phase0 = seated yaw [rad].
    slot_q = (slide q, hinge q, slide qd, hinge qd); slot_eq = (thread eq, park eq) in MJWarp numbering."""
    s = wp.tid()
    w = slot_world[s]
    tb = slot_top[s]
    X_s = body_q[tb] * slot_sock[s]
    ps = wp.transform_get_translation(X_s)
    qs = wp.transform_get_rotation(X_s)
    zs = wp.quat_rotate(qs, wp.vec3(0.0, 0.0, 1.0))
    om_top = wp.spatial_bottom(body_qd[tb])
    qsl = slot_q[s, 0]
    qhi = slot_q[s, 1]
    dsl = slot_q[s, 2]
    dhi = slot_q[s, 3]
    e = engaged[s]
    if e >= 0:
        # release: unscrewed back to the mouth and turning out
        if joint_q[qsl] < gate2[2] and joint_qd[dhi] < 0.5:
            eq_active[w, slot_weld[s, e]] = False
            eq_active[w, slot_eq[s, 0]] = False
            eq_active[w, slot_eq[s, 1]] = True
            joint_q[qsl] = 0.0
            joint_qd[dsl] = 0.0
            leg_busy[w, slot_leg_id[s, e]] = 0
            engaged[s] = -1
        return
    nleg = slot_legs.shape[1]
    for i in range(nleg):
        lb = slot_legs[s, i]
        if lb < 0:
            continue
        if leg_busy[w, slot_leg_id[s, i]] != 0:
            continue
        X_l = body_q[lb]
        ql = wp.transform_get_rotation(X_l)
        tip = wp.transform_point(X_l, tip_local)
        p = wp.quat_rotate_inv(qs, tip - ps)
        zl = wp.quat_rotate(ql, wp.vec3(0.0, 0.0, 1.0))
        off = wp.sqrt(p[0] * p[0] + p[1] * p[1])
        spin = wp.dot(zs, wp.spatial_bottom(body_qd[lb]) - om_top)
        ok = p[2] >= gate[0] and p[2] <= gate[1] and wp.dot(zs, zl) > gate[2] and off < gate[3] and spin > gate2[1]
        xl = wp.quat_rotate_inv(qs, wp.quat_rotate(ql, wp.vec3(1.0, 0.0, 0.0)))
        psi = wp.atan2(xl[1], xl[0])
        if gate2[0] >= 0.0:
            err = wrap_pi(psi - phase0 - 2.0 * wp.pi * (p[2] - stub_len) / pitch)
            ok = ok and wp.abs(err) < gate2[0]
        if not ok:
            continue
        # catch: move the follower RETREAT deeper than the resting tip (lip clears the tip), weld at the current pose
        s0 = wp.max(p[2] - lip_depth + gate2[3], 0.0)
        h0 = s0 / k_lead
        joint_q[qsl] = s0
        joint_q[qhi] = h0
        joint_qd[dhi] = spin
        joint_qd[dsl] = k_lead * spin
        X_f = X_s * wp.transform(wp.vec3(0.0, 0.0, s0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), h0))
        rel = wp.transform_inverse(X_f) * X_l
        rp = wp.transform_get_translation(rel)
        rq = wp.transform_get_rotation(rel)            # warp (x, y, z, w) -> MuJoCo (w, x, y, z)
        we = slot_weld[s, i]
        eq_data[w, we] = vec11(0.0, 0.0, 0.0, rp[0], rp[1], rp[2], rq[3], rq[0], rq[1], rq[2], 1.0)
        eq_active[w, we] = True
        eq_active[w, slot_eq[s, 0]] = True
        eq_active[w, slot_eq[s, 1]] = False
        engaged[s] = i
        leg_busy[w, slot_leg_id[s, i]] = 1
        n_catch[s] = n_catch[s] + 1
        catch_yaw[s] = psi
        return


class HelicalCoupling:
    """Catch / release logic for a replicated model built with build_utter_helical.

    slots: list of (world, socket k, [leg j, ...]) to watch; default every world, every socket in h.helical, every
    leg with a weld for it. nb_world: bodies per world (template body count before replicate())."""

    def __init__(self, model: newton.Model, solver, h: UtterHandles, nb_world: int, nworld: int, slots=None,
                 catch: dict | None = None, phase_gate: bool = True):
        self.model, self.solver, self.h = model, solver, h
        c = dict(CATCH, **(catch or {}))
        self.catch = c
        p = h.params
        dev = model.device
        mjm = solver.mj_model
        # MuJoCo equality index of each Newton equality of the template (world 0 row of the solver's map)
        m2n = solver.mjc_eq_to_newton_eq.numpy()[0]
        n2m = {int(n): i for i, n in enumerate(m2n) if n >= 0}
        hel = h.helical
        jq_start = model.joint_q_start.numpy()
        jqd_start = model.joint_qd_start.numpy()
        nj_world = model.joint_count // nworld
        if slots is None:
            ks = sorted({k for (k, _) in hel["welds"]})
            slots = [(w, k, sorted(j for (kk, j) in hel["welds"] if kk == k)) for w in range(nworld) for k in ks]
        nl = max(len(js) for _, _, js in slots)
        bl = lambda b, w: w * nb_world + b
        top, sock, world, qidx, eqs, legs, welds, legid = [], [], [], [], [], [], [], []
        sl_tf = socket_local_xforms(p)

        def find(newton_eq):
            if newton_eq not in n2m:
                raise KeyError(f"Newton equality {newton_eq} has no MuJoCo equality")
            return n2m[newton_eq]

        for w, k, js in slots:
            _, _, jsl, jhi = h.followers[k]
            gsl, ghi = w * nj_world + jsl, w * nj_world + jhi
            top.append(bl(h.top, w)); sock.append(sl_tf[k]); world.append(w)
            qidx.append([jq_start[gsl], jq_start[ghi], jqd_start[gsl], jqd_start[ghi]])
            eqs.append([find(hel["thread"][k]), find(hel["park"][k])])
            legs.append([bl(h.legs[j], w) for j in js] + [-1] * (nl - len(js)))
            welds.append([find(hel["welds"][(k, j)]) for j in js] + [-1] * (nl - len(js)))
            legid.append(list(js) + [0] * (nl - len(js)))
        i32 = lambda a: wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=dev)
        self.n = len(slots)
        self.slot_top, self.slot_world = i32(top), i32(world)
        self.slot_sock = wp.array(sock, dtype=wp.transform, device=dev)
        self.slot_q, self.slot_eq = i32(qidx), i32(eqs)
        self.slot_legs, self.slot_weld, self.slot_leg_id = i32(legs), i32(welds), i32(legid)
        self.engaged = wp.full(self.n, -1, dtype=wp.int32, device=dev)
        self.leg_busy = wp.zeros((nworld, len(h.legs)), dtype=wp.int32, device=dev)
        self.n_catch = wp.zeros(self.n, dtype=wp.int32, device=dev)
        self.catch_yaw = wp.zeros(self.n, dtype=float, device=dev)
        self.tip_local = wp.vec3(0.0, 0.0, p["leg_len"] + p["collar_t"] + p["stub_len"])
        self.k_lead = p["pitch"] / (2 * math.pi)
        self.gate = wp.vec4(c["min_depth"], c["max_depth"], math.cos(math.radians(c["max_tilt_deg"])), c["max_offset"])
        self.gate2 = wp.vec4(math.radians(c["phase_deg"]) if phase_gate else -1.0, c["min_spin"], RELEASE_SLIDE, RETREAT)
        self.slots = slots
        # stiff joint equalities (thread / park) and the weld solref, per world (MJWarp eq_solref has a world dim)
        esr = solver.mjw_model.eq_solref.numpy()
        for k in hel["thread"]:
            esr[..., find(hel["thread"][k]), :] = THREAD_SOLREF
            esr[..., find(hel["park"][k]), :] = THREAD_SOLREF
        for kj in hel["welds"]:
            esr[..., find(hel["welds"][kj]), :] = WELD_SOLREF
        solver.mjw_model.eq_solref.assign(esr)
        esi = solver.mjw_model.eq_solimp.numpy()
        for i in [find(hel["thread"][k]) for k in hel["thread"]] + [find(hel["park"][k]) for k in hel["park"]] + \
                [find(e) for e in hel["welds"].values()]:
            esi[..., i, :] = EQ_SOLIMP
        solver.mjw_model.eq_solimp.assign(esi)

    def update(self, state: newton.State):
        d, m = self.solver.mjw_data, self.solver.mjw_model
        wp.launch(helical_kernel, dim=self.n, device=self.model.device,
                  inputs=[state.body_q, state.body_qd, state.joint_q, state.joint_qd, self.slot_top, self.slot_sock,
                          self.slot_world, self.slot_q, self.slot_eq, self.slot_legs, self.slot_weld, self.slot_leg_id,
                          self.tip_local, self.k_lead, self.h.params["stub_len"], self.h.params["pitch"],
                          self.gate, self.gate2, d.eq_active, m.eq_data, LIP_DEPTH, math.radians(PHASE_OFFSET_DEG), self.engaged, self.leg_busy, self.n_catch,
                          self.catch_yaw])

    def slide(self, state: newton.State) -> np.ndarray:
        q = state.joint_q.numpy()
        return q[self.slot_q.numpy()[:, 0]]
