"""Automatic checks for one UTTER variant (HolidayFactory-style executable checks).

Each check returns a dict  {"ok": bool, "reason": str, **metrics}.  `reason` is a short
failure code ("" when ok) so the report can count failures by cause.

  conformance  : the compiled model matches the variant spec (footprint, socket centres,
                 leg length, masses) and the thread profile is valid (ridges overlap,
                 positive clearances, the stub fits in the socket)
  collider     : thread-piece counts per leg / socket, every collision mesh has a convex
                 hull, no penetrating contact in the initial layout
  articulation : 5 free joints (top + 4 legs), no other joints, no actuators, no active
                 equality, each free body is its own kinematic tree
  idle         : zero action for IDLE_S after SETTLE_S: every free body moves < IDLE_TOL (G5)
  interaction  : one leg screwed into one socket by the torque + push controller of
                 tests/test_convex_thread.py: the tip ends on the socket axis (< 1 mm), seats
                 within INTERACT_S without going past the seat, and advances one pitch per
                 turn (+-5 %); max penetration is logged for G4
  hold         : after seating, zero action for HOLD_S: the leg loses < HOLD_TOL of depth

Thresholds are fixed here before any variant run; the first four are cheap (no stepping).
"""
import math

import mujoco
import numpy as np

from fad_sim.gen.build import BOSS_INSET

# thresholds (fixed before results)
DIM_TOL = 1e-4          # m, compiled vs spec dimensions
MASS_RTOL = 1e-3
PEN_TOL = 1e-4          # m, initial-layout penetration allowed
SETTLE_S, IDLE_S, IDLE_TOL = 0.5, 2.0, 5e-4       # G5: drift < 0.5 mm in 2 s
INTERACT_S = 8.0        # s, same as tests/test_convex_thread.py
SEAT_MARGIN = 0.0015    # m, seated = tip depth > stub_len - 1.5 mm (test_convex_thread.py)
OVERSHOOT = 0.001       # m, tip deeper than stub_len + 1 mm: the leg went through the boss
AXIS_TOL = 0.001        # m, tip farther than this from the socket axis: not in the socket
RATE_RTOL = 0.05        # advance per turn within 5 % of the pitch
HOLD_S, HOLD_TOL = 2.0, 5e-4
FOLLOWER_MASS = 0.02    # kg, the four helical follower bodies stay on the top in convex mode


def _ok(**kw):
    return dict(ok=True, reason="", **kw)


def _fail(reason, **kw):
    return dict(ok=False, reason=reason, **kw)


def _top_local_aabb(m, body):
    """AABB in the body frame over the body's own collision geoms (top plate, rim, bosses)."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
        w = corners @ R.T + m.geom_pos[g]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return lo, hi


def thread_counts(m):
    leg = [sum(1 for g in range(m.ngeom) if (m.geom(g).name or "").startswith(f"leg{k}_thr")) for k in range(4)]
    sock = [sum(1 for g in range(m.ngeom) if (m.geom(g).name or "").startswith(f"sock{k}_thr")) for k in range(4)]
    return leg, sock


def conformance(m, p, pr):
    top = m.body("top").id
    lo, hi = _top_local_aabb(m, top)
    L, W = hi[0] - lo[0], hi[1] - lo[1]
    bx, by = p["boss_xy"]
    sock_err = max(np.abs(m.body_pos[m.body(f"socket{k}").id][:2] - np.array([sx * bx, sy * by])).max()
                   for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]))
    leg_g = m.geom("leg0_shaft").id
    leg_len = 2 * m.geom_aabb[leg_g, 5]
    mass_top_sub = m.body_subtreemass[top]
    mass_legs = [m.body_mass[m.body(f"leg{k}").id] for k in range(4)]
    exp_top = p["mass_top"] + 4 * FOLLOWER_MASS
    met = dict(L=L, W=W, socket_err=sock_err, leg_len=leg_len, mass_top_subtree=mass_top_sub,
               mass_total=mass_top_sub + sum(mass_legs), radial_overlap=pr["m_crest"] - pr["f_crest"],
               flank_b=pr["b"])
    # the corner bosses stay inside the footprint (upstream: they merge into the rim corner, 2 mm from the edge)
    if bx + p["boss_r"] > p["L"] / 2 + 1e-9 or by + p["boss_r"] > p["W"] / 2 + 1e-9:
        return _fail("conformance:boss_outside_top", **met)
    if abs(L - p["L"]) > DIM_TOL or abs(W - p["W"]) > DIM_TOL:
        return _fail("conformance:footprint", **met)
    if sock_err > DIM_TOL:
        return _fail("conformance:socket_pos", **met)
    if abs(leg_len - p["leg_len"]) > DIM_TOL:
        return _fail("conformance:leg_len", **met)
    if abs(mass_top_sub - exp_top) > MASS_RTOL * exp_top or any(abs(x - p["mass_leg"]) > MASS_RTOL * p["mass_leg"] for x in mass_legs):
        return _fail("conformance:mass", **met)
    if not (pr["m_crest"] - pr["f_crest"] > 0):
        return _fail("conformance:no_ridge_overlap", **met)          # ridges miss each other: no thread
    if pr["b"] <= 0 or pr["f_root"] - pr["m_crest"] <= 0:
        return _fail("conformance:bad_profile", **met)
    if p["stub_len"] > p["sock_depth"]:
        return _fail("conformance:stub_longer_than_socket", **met)
    return _ok(**met)


def collider(m, initial_qpos=None):
    leg, sock = thread_counts(m)
    met = dict(leg_pieces=leg, socket_pieces=sock, ngeom=int(m.ngeom))
    if len(set(leg)) != 1 or len(set(sock)) != 1 or leg[0] == 0 or sock[0] == 0:
        return _fail("collider:piece_count", **met)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]):
            if m.mesh_graphadr[m.geom_dataid[g]] < 0:
                return _fail("collider:no_convex_hull", geom=m.geom(g).name, **met)
    d = mujoco.MjData(m)
    if initial_qpos is not None:
        d.qpos[:] = initial_qpos
    mujoco.mj_forward(m, d)
    pen = max([-c.dist for c in d.contact[:d.ncon]], default=0.0)
    met.update(initial_contacts=int(d.ncon), initial_penetration=float(pen))
    if pen > PEN_TOL:
        c = min(d.contact[:d.ncon], key=lambda c: c.dist)
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        return _fail("collider:initial_penetration", pair=f"{b1}/{b2}", **met)
    return _ok(**met)


def articulation(m):
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    names = sorted(m.body(m.jnt_bodyid[j]).name for j in free)
    roots = sorted({int(m.body_rootid[m.jnt_bodyid[j]]) for j in free})
    met = dict(njnt=int(m.njnt), nfree=len(free), nu=int(m.nu), neq=int(m.neq), nv=int(m.nv))
    if names != ["leg0", "leg1", "leg2", "leg3", "top"] or m.njnt != 5:
        return _fail("articulation:joints", free_bodies=names, **met)
    if len(roots) != 5:
        return _fail("articulation:trees", **met)
    if m.nu != 0:
        return _fail("articulation:actuators", **met)
    if m.neq and np.any(m.eq_active0):
        return _fail("articulation:active_equality", **met)
    for k in range(4):           # socket bodies are fixed to the top in convex mode
        if m.body_jntnum[m.body(f"socket{k}").id] != 0:
            return _fail("articulation:socket_joint", **met)
    return _ok(**met)


def _free_bodies(m):
    return [m.body(n).id for n in ("top", "leg0", "leg1", "leg2", "leg3")]


def idle(m):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ids = _free_bodies(m)
    for _ in range(int(SETTLE_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    x0 = d.xpos[ids].copy()
    drift = np.zeros(len(ids))
    for i in range(int(IDLE_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if i % 10 == 0:
            if not np.all(np.isfinite(d.qpos)):
                return _fail("idle:nan")
            drift = np.maximum(drift, np.linalg.norm(d.xpos[ids] - x0, axis=1))
    met = dict(max_drift=float(drift.max()), worst_body=m.body(ids[int(drift.argmax())]).name)
    if drift.max() >= IDLE_TOL:
        return _fail("idle:drift", **met)
    return _ok(**met)


def place_leg(m, d, v, p):
    """Put leg v['leg'] 1.5 mm outside socket v['socket'] with the variant's start yaw, tilt and offset."""
    k, j = int(v.get("socket", 0)), int(v.get("leg", 1))
    s = m.body(f"socket{k}").id
    ps, Rs, qs = d.xpos[s].copy(), d.xmat[s].reshape(3, 3).copy(), d.xquat[s].copy()
    yaw, tilt = float(v.get("start_yaw", 0.0)), math.radians(float(v.get("start_tilt_deg", 0.0)))
    q = np.zeros(4); mujoco.mju_mulQuat(q, qs, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
    q2 = np.zeros(4); mujoco.mju_mulQuat(q2, q, np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0, 0]))
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q2); R = R.reshape(3, 3)
    l_tip = p["leg_len"] + p["collar_t"] + p["stub_len"]
    off = float(v.get("start_offset", 0.0))
    tip = ps + Rs[:, 2] * -0.0015 + Rs[:, 0] * off
    adr = m.jnt_qposadr[m.joint(f"leg{j}").id]
    d.qpos[adr:adr + 3] = tip - R[:, 2] * l_tip
    d.qpos[adr + 3:adr + 7] = q2
    mujoco.mj_forward(m, d)
    return k, j


def interaction(m, v, p):
    """Screw one leg in (torque + push), then let go and check it stays (hold). Returns (interaction, hold)."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    k, j = place_leg(m, d, v, p)
    s, l, top = m.body(f"socket{k}").id, m.body(f"leg{j}").id, m.body("top").id
    tip = m.site(f"leg{j}_tip").id
    dt = m.opt.timestep
    seat = p["stub_len"]
    v1, v2 = np.zeros(6), np.zeros(6)

    def depth():
        zs = d.xmat[s].reshape(3, 3)[:, 2]
        return float((d.site_xpos[tip] - d.xpos[s]) @ zs), zs

    def rel_angle():
        """Angle of the leg about the socket axis, from the two orientations (no velocity integration)."""
        x = d.xmat[s].reshape(3, 3).T @ d.xmat[l].reshape(3, 3)[:, 0]
        return math.atan2(x[1], x[0])

    def off_axis():
        r = d.site_xpos[tip] - d.xpos[s]
        zs = d.xmat[s].reshape(3, 3)[:, 2]
        return float(np.linalg.norm(r - zs * (r @ zs)))

    hist, ang, spin, tau, pen, seated_for, t_seat = [], 0.0, 0.0, 0.0, 0.0, 0, None
    a_prev = rel_angle()
    n = int(INTERACT_S / dt)
    for i in range(n):
        dep, zs = depth()
        if i % 5 == 0:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, l, v1, 0)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, top, v2, 0)
            spin = float((v1[:3] - v2[:3]) @ zs)
            tau = float(np.clip(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3))
            if d.ncon:
                pen = max(pen, max(-c.dist for c in d.contact[:d.ncon]))
        d.xfrc_applied[l] = np.r_[2 * zs, tau * zs]
        mujoco.mj_step(m, d)
        a_now = rel_angle()
        ang += (a_now - a_prev + math.pi) % (2 * math.pi) - math.pi      # unwrapped relative turn
        a_prev = a_now
        if not np.all(np.isfinite(d.qpos)):
            return _fail("interaction:nan", t=d.time), _fail("hold:skipped")
        if i % 50 == 0:
            hist.append((ang / 2 / math.pi, dep))
        seated_for = seated_for + 1 if dep > seat - SEAT_MARGIN else 0
        if seated_for * dt >= 0.3:             # seated and staying there: stop early
            t_seat = d.time - 0.3
            break
    dep, zs = depth()
    H = np.array(hist + [(ang / 2 / math.pi, dep)])
    # fit window: from one pitch past 3 mm (the first ridge is not engaged yet and the leg slides
    # in ~1.5 mm as the thread catches; test_convex_thread.py starts at 3 mm) to 4 mm before the seat
    sel = (H[:, 1] > 0.003 + p["pitch"]) & (H[:, 1] < seat - 0.004)
    rate = float(np.polyfit(H[sel, 0], H[sel, 1], 1)[0]) if sel.sum() > 3 else float("nan")
    met = dict(depth=dep, off_axis=off_axis(), turns=float(ang / 2 / math.pi), advance_per_turn=rate,
               t_seat=t_seat, max_penetration=float(pen), socket=k, leg=j)
    if met["off_axis"] > AXIS_TOL:
        return _fail("interaction:off_axis", **met), _fail("hold:skipped")
    if dep > seat + OVERSHOOT:
        return _fail("interaction:overshoot", **met), _fail("hold:skipped")
    if dep <= seat - SEAT_MARGIN:
        why = "interaction:no_catch" if dep < 0.003 else "interaction:jam"
        return _fail(why, **met), _fail("hold:skipped")
    if not abs(rate - p["pitch"]) < RATE_RTOL * p["pitch"]:     # nan: went in without turning through the thread
        res = _fail("interaction:advance_rate", **met)
    else:
        res = _ok(**met)

    # hold: let go
    d.xfrc_applied[l] = 0
    d0 = dep
    loss = 0.0
    for i in range(int(HOLD_S / dt)):
        mujoco.mj_step(m, d)
        if i % 10 == 0:
            if not np.all(np.isfinite(d.qpos)):
                return res, _fail("hold:nan")
            loss = max(loss, d0 - depth()[0])
    hold = _ok(depth_loss=loss) if loss < HOLD_TOL else _fail("hold:depth_loss", depth_loss=loss)
    return res, hold


ORDER = ("conformance", "collider", "articulation", "idle", "interaction", "hold")


def run_all(m, p, pr, v, stop_on_fail=True):
    """All checks on one compiled variant, in ORDER. A cheap failure skips the rest (stop_on_fail)."""
    out = {}
    for name, fn in (("conformance", lambda: conformance(m, p, pr)), ("collider", lambda: collider(m)),
                     ("articulation", lambda: articulation(m)), ("idle", lambda: idle(m))):
        out[name] = fn()
        if stop_on_fail and not out[name]["ok"]:
            return out
    out["interaction"], out["hold"] = interaction(m, v, p)
    return out
