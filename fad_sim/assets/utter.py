"""UTTER table as a Newton ModelBuilder asset (code-generated, no MJCF import).

Mirrors `g1_utter/asset.py` (`assets/utter/utter.xml`) body for body and geom for geom, from the same
parameter file `assets/utter/utter_params.json`, so an upstream parameter change reaches both sides.
`tests/test_newton_asset_parity.py` compiles both into MuJoCo models and checks they agree.

Only the collision model is built; the helix-tube visual meshes of utter.xml are visual-only and dropped
(SolverMuJoCo skips visual-only geoms). The helical follower joints of utter.xml are not built here:
this module serves the convex-thread mode, where they are frozen (see fad_sim/thread/convex.py and
docs/decisions/004-helical-mode-on-newton.md for the helical mode).

Frames are the same as in g1_utter/asset.py: top origin at the table surface centre, socket frames at
the socket mouths with +z into the socket, leg origin at the foot with +z toward the threaded stub.

One structural difference: utter.xml has a child body per socket (0.02 kg, frozen in convex mode). Here the
socket frames are sites on the top and their mass is lumped into the top (same total mass, centre of mass
and inertia). A separate body without shapes makes SolverMuJoCo add contact excludes for it, and MuJoCo
applies excludes per weld group, so a jointless socket body silently disabled every top-leg contact.
Newton quaternions are (x, y, z, w); MuJoCo ones are (w, x, y, z).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

from .hull import convex_hull

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARAMS_JSON = os.path.join(ROOT, "assets", "utter", "utter_params.json")
# Products built by add_utter (threaded legs screwed into corner bosses). Sizes: docs/furniture.md.
PRODUCTS = {
    "utter_table": PARAMS_JSON,
    "utter_stool": os.path.join(ROOT, "assets", "utter_stool", "utter_stool_params.json"),
}
NSEG = 16                     # boxes in the bore wall ring of each boss (g1_utter/asset.py)

# MuJoCo defaults of utter.xml (<default><geom friction="0.6 0.01 0.001" solref="0.004 1" condim="4"/>)
DEFAULT_FRICTION = (0.6, 0.01, 0.001)
DEFAULT_SOLREF = (0.004, 1.0)
DEFAULT_CONDIM = 4
LEG_FRICTION = (0.6, 0.01, 0.002)       # leg shaft and collar, condim 6
MJ_DEFAULT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)

# Every shape of this asset carries explicit MuJoCo contype/conaffinity bits, tagged with this domain
# so SolverMuJoCo keeps them as authored (it only does so when all colliding shapes share one domain).
MASK_DOMAIN = 7001


CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))     # socket k sits at (sx * boss_xy[0], sy * boss_xy[1])


def load_params(path: str = PARAMS_JSON, **overrides) -> dict:
    with open(path) as f:
        p = json.load(f)
    p.update(overrides)
    p["leg_len"] = p["H"] - p["boss_h"]
    return p


def load_product(name: str, **overrides) -> dict:
    """Params of a product in PRODUCTS, e.g. load_product("utter_stool")."""
    p = load_params(PRODUCTS[name], **overrides)
    p["product"] = name
    return p


def socket_xy(p: dict) -> list[tuple[float, float]]:
    """(x, y) of each socket in the top frame, in socket order k = 0, 1, ... (one leg per socket)."""
    bx, by = p["boss_xy"]
    return [(sx * bx, sy * by) for sx, sy in CORNERS]


def n_legs(p: dict) -> int:
    return len(socket_xy(p))


def socket_local_xforms(p: dict) -> list[wp.transform]:
    """Socket frames in the top frame: at the mouth, +z into the socket (= +z of the top)."""
    return [wp.transform(wp.vec3(x, y, -p["boss_h"]), wp.quat_identity()) for x, y in socket_xy(p)]


def quat_axis_angle(axis, angle) -> wp.quat:
    return wp.quat_from_axis_angle(wp.vec3(*axis), float(angle))


def mj_quat_to_wp(q_wxyz) -> wp.quat:
    w, x, y, z = q_wxyz
    return wp.quat(x, y, z, w)


@dataclass
class UtterHandles:
    """Indices into the builder for the parts of one UTTER instance."""
    top: int = -1
    legs: list = field(default_factory=list)
    sockets: list = field(default_factory=list)       # site indices of the socket frames (on the top)
    shapes: dict = field(default_factory=dict)        # label -> shape index
    sites: dict = field(default_factory=dict)         # label -> site (shape) index
    params: dict = field(default_factory=dict)
    followers: list = field(default_factory=list)     # helical mode: (slide body, hinge body, slide joint, hinge joint)


SOCKET_MASS, SOCKET_I = 0.02, 2e-5          # socket follower bodies of utter.xml, lumped into the top


def lump_inertia(parts):
    """Mass, centre of mass and inertia (about the com) of rigidly joined (mass, com, inertia) parts."""
    mass = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, I in parts:
        r = c - com
        inertia += I + m * (r @ r * np.eye(3) - np.outer(r, r))
    return mass, com, inertia


def ensure_mujoco_attributes(builder: newton.ModelBuilder) -> None:
    """Register SolverMuJoCo's custom attributes once (condim, solref, contype, ...)."""
    if not getattr(builder, "_fad_mujoco_attrs", False):
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder._fad_mujoco_attrs = True


def shape_cfg(builder, friction=DEFAULT_FRICTION, density=0.0) -> newton.ModelBuilder.ShapeConfig:
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.density = density          # masses come from the explicit body inertials, as in utter.xml
    cfg.mu, cfg.mu_torsional, cfg.mu_rolling = friction
    cfg.margin = 0.0
    cfg.gap = 0.0                  # MuJoCo geom gap; Newton's default rigid_gap (0.1 m) would change contacts
    return cfg


def mj_attrs(condim=DEFAULT_CONDIM, solref=DEFAULT_SOLREF, contype=1, conaffinity=1, group=0, solimp=MJ_DEFAULT_SOLIMP):
    """MuJoCo per-geom values, written as SolverMuJoCo custom attributes."""
    return {
        "mujoco:condim": int(condim),
        "mujoco:solref": wp.vec2(*solref),
        "mujoco:solref_mode": 1,                      # SOLREF_MODE_RAW: pass solref through unchanged
        "mujoco:geom_solimp": solimp,
        "mujoco:contype": int(contype),
        "mujoco:conaffinity": int(conaffinity),
        "mujoco:collision_mask_domain": MASK_DOMAIN,
        "mujoco:geom_group": int(group),
    }


# Helical-mode follower joints (utter.xml sock{k}_slide / sock{k}_hinge): damping 0.5 / 0.002, hinge frictionloss 0.03.
FOLLOWER_DAMPING = (0.5, 0.002)
FOLLOWER_FRICTIONLOSS = 0.03
# Slide armature [kg]. MuJoCo's soft equalities are as stiff as the effective mass they act on, and a 0.01 kg
# slide link lets the park / thread equalities give way by about 1 mm under a 2 N push. Through the thread
# coupling the armature adds only 1.0 * (pitch / 2pi)^2 = 5e-7 kg m^2 to the turning inertia (leg: 3e-5).
FOLLOWER_SLIDE_ARMATURE = 1.0
# Hinge armature [kg m^2]. With the leg (3e-5) and the 1e-5 hinge link alone, the G1 hand drive (speed loop, gain
# 0.05 N m s/rad, updated every 5 ms) overshoots and the screwing leg flips between -12 and +14 rad/s. The convex
# threads damp that through contact. 1e-4 makes the loop stable; with the hinge friction (0.03 N m) and damping
# (0.002) of utter.xml the leg then turns at about 0.87 rev/s, as on the convex threads (about 0.9 rev/s, CPU, one run).
FOLLOWER_HINGE_ARMATURE = 1.0e-4


def _add_followers(builder, h, top_xform, sock_pos, L, slide_max):
    """Slide + hinge link per socket, children of the top, axis = socket +z (into the socket)."""
    joints = []
    I = wp.mat33(*np.diag([SOCKET_I] * 3).flatten())
    for k, c in enumerate(sock_pos):
        X = wp.transform(wp.vec3(*map(float, c)), wp.quat_identity())
        Xw = top_xform * X
        sl = builder.add_link(xform=Xw, mass=SOCKET_MASS / 2, inertia=I, label=L(f"sock{k}_slider"), lock_inertia=True)
        hi = builder.add_link(xform=Xw, mass=SOCKET_MASS / 2, inertia=I, label=L(f"sock{k}_follower"), lock_inertia=True)
        js = builder.add_joint_prismatic(h.top, sl, parent_xform=X, axis=(0.0, 0.0, 1.0), limit_lower=0.0,
                                         limit_upper=slide_max, damping=FOLLOWER_DAMPING[0], armature=FOLLOWER_SLIDE_ARMATURE, target_ke=0.0,
                                         target_kd=0.0, label=L(f"sock{k}_slide"))
        jh = builder.add_joint_revolute(sl, hi, axis=(0.0, 0.0, 1.0), damping=FOLLOWER_DAMPING[1], target_ke=0.0,
                                        target_kd=0.0, friction=FOLLOWER_FRICTIONLOSS, armature=FOLLOWER_HINGE_ARMATURE,
                                        label=L(f"sock{k}_hinge"))
        h.followers.append((sl, hi, js, jh))
        joints += [js, jh]
    return joints


def cone_points(r0, r1, h, n=32) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([np.c_[r0 * np.cos(a), r0 * np.sin(a), np.zeros(n)],
                           np.c_[r1 * np.cos(a), r1 * np.sin(a), np.full(n, h)]])


def hull_mesh(points) -> newton.Mesh:
    v, f = convex_hull(points)
    return newton.Mesh(v.astype(np.float32), f.flatten(), compute_inertia=False)


def add_utter(builder: newton.ModelBuilder, params: dict | None = None, *, ground: bool = True,
              top_xform: wp.transform | None = None, leg_xforms: list | None = None,
              label_prefix: str = "", stub_radius: float | None = None, thread_bit: int = 0,
              stub: bool = True, bore: bool = True, followers: bool = False,
              follower_slide_max: float = 0.02) -> UtterHandles:
    """Add one UTTER table (top with 4 socket sites + 4 free legs) to `builder`.

    Default poses are those of utter.xml: the top upside down on the floor, the legs side by side
    on the floor at x = -0.22 m. Call once per world (inside builder.begin_world()/end_world() or
    before builder.replicate()).

    stub_radius, thread_bit: used by fad_sim.thread.convex. The convex-thread mode shrinks the stub to
    the thread core and lets the stub and the bore wall boxes collide with the thread pieces
    (contype/conaffinity |= thread_bit), as g1_utter/thread_convex.py does.
    stub, bore: False leaves out the stub cylinder / the bore wall boxes (fad_sim.thread.sdf_mesh puts one
    continuous thread mesh in their place).
    followers: True builds the helical-mode socket followers of utter.xml (fad_sim.thread.helical): per socket a
    slide link and a hinge link on the top, both 0.01 kg, in the top's articulation, instead of lumping the
    socket mass into the top, slide range [0, follower_slide_max] (utter.xml: 0.02).
    Handles: h.followers[k] = (slide body, hinge body, slide joint, hinge joint).
    """
    ensure_mujoco_attributes(builder)
    p = dict(params or load_params())
    p.setdefault("leg_len", p["H"] - p["boss_h"])
    h = UtterHandles(params=p)
    L = lambda s: label_prefix + s

    def add_shape(kind, body, label, xform, cfg, attrs, **kw):
        fn = getattr(builder, f"add_shape_{kind}")
        i = fn(body, xform=xform, cfg=cfg, label=L(label), custom_attributes=attrs, **kw)
        h.shapes[label] = i
        return i

    if ground:
        gcfg = shape_cfg(builder)
        i = builder.add_shape_plane(body=-1, width=3.0, length=3.0, cfg=gcfg, label=L("floor"),
                                    custom_attributes=mj_attrs())
        h.shapes["floor"] = i

    # ---- top: free body, upside down (quat 0 1 0 0 in utter.xml), surface 0.5 mm above the floor
    top_inertia = np.array([p["W"] ** 2 + 0.03 ** 2, p["L"] ** 2 + 0.03 ** 2, p["L"] ** 2 + p["W"] ** 2]) * p["mass_top"] / 12
    top_inertia = np.round(top_inertia, 5)            # utter.xml writes them with %.5f
    if top_xform is None:
        top_xform = wp.transform(wp.vec3(0.0, 0.0, 0.0005), mj_quat_to_wp((0, 1, 0, 0)))
    bx, by = p["boss_xy"]
    sock_pos = [np.array([x, y, -p["boss_h"]]) for x, y in socket_xy(p)]
    lumped = [] if followers else [(SOCKET_MASS, c, np.diag([SOCKET_I] * 3)) for c in sock_pos]
    top_com = np.array([0.0, 0.0, p.get("top_com_z", -0.012)])
    mass, com, inertia = lump_inertia([(p["mass_top"], top_com, np.diag(top_inertia))] + lumped)
    h.top = builder.add_link(xform=top_xform, mass=mass, com=wp.vec3(*com), inertia=wp.mat33(*inertia.flatten()),
                             label=L("top"), lock_inertia=True)
    joints = [builder.add_joint_free(h.top, label=L("top_free"))]
    if followers:
        joints += _add_followers(builder, h, top_xform, sock_pos, L, follower_slide_max)
    builder.add_articulation(joints, label=L("top"))
    cfg = shape_cfg(builder)
    hx, hy = p["L"] / 2, p["W"] / 2
    tf = lambda pos, q=None: wp.transform(wp.vec3(*map(float, pos)), q if q is not None else wp.quat_identity())
    add_shape("box", h.top, "plate", tf((0, 0, -p["plate_t"] / 2)), cfg, mj_attrs(),
              hx=hx, hy=hy, hz=p["plate_t"] / 2)
    zr = -p["plate_t"] - p["rim_h"] / 2
    for n, s in enumerate((-1, 1)):
        add_shape("box", h.top, f"rim_long{n}", tf((0, s * (hy - p["rim_t"] / 2), zr)), cfg, mj_attrs(),
                  hx=hx - 0.03, hy=p["rim_t"] / 2, hz=p["rim_h"] / 2)
        add_shape("box", h.top, f"rim_short{n}", tf((s * (hx - p["rim_t"] / 2), 0, zr)), cfg, mj_attrs(),
                  hx=p["rim_t"] / 2, hy=hy - 0.03, hz=p["rim_h"] / 2)
    rib_h = 0.02
    d = math.hypot(bx, by)
    ang = math.atan2(by, bx)
    for n, a in enumerate((ang, -ang)):
        add_shape("box", h.top, f"rib{n}", tf((0, 0, -p["plate_t"] - rib_h / 2), quat_axis_angle((0, 0, 1), a)),
                  cfg, mj_attrs(), hx=d - p["boss_r"], hy=0.003, hz=rib_h / 2)
    ring_t = p["boss_r"] - p["sock_r"]
    seg_w = 2 * p["boss_r"] * math.tan(math.pi / NSEG)
    for k, (cx, cy) in enumerate(socket_xy(p)):
        zb = -p["boss_h"]
        zc = zb + p["sock_depth"]
        h_solid = -p["plate_t"] - zc
        add_shape("cylinder", h.top, f"boss{k}", tf((cx, cy, zc + h_solid / 2)), cfg, mj_attrs(),
                  radius=p["boss_r"], half_height=h_solid / 2)
        for j in range(NSEG if bore else 0):
            th = 2 * math.pi * j / NSEG
            rc = p["sock_r"] + ring_t / 2
            # utter.xml rounds these positions to 5 decimals and the angle to 3 (degrees)
            pos = (round(cx + rc * math.cos(th), 5), round(cy + rc * math.sin(th), 5), zb + p["sock_depth"] / 2)
            q = quat_axis_angle((0, 0, 1), math.radians(round(math.degrees(th), 3)))
            add_shape("box", h.top, f"bore{k}_{j}", tf(pos, q), cfg, mj_attrs(contype=1 | thread_bit, conaffinity=1 | thread_bit),
                      hx=ring_t / 2, hy=seg_w / 2, hz=p["sock_depth"] / 2)
    # socket frames: sites at each mouth, +z into the socket (= +z of the top)
    for k, c in enumerate(sock_pos):
        h.sites[f"socket{k}"] = builder.add_site(h.top, xform=tf(c), label=L(f"socket{k}"), scale=(0.004, 0.004, 0.004))
        h.sockets.append(h.sites[f"socket{k}"])

    # ---- legs: free bodies lying side by side (euler 0 90 0 in utter.xml)
    shaft = hull_mesh(cone_points(p["leg_r_foot"], p["leg_r_top"], p["leg_len"]))
    z0 = p["leg_len"]
    lcfg = shape_cfg(builder, friction=LEG_FRICTION)
    rest_x, rest_y0, rest_dy = p.get("leg_rest", (-0.22, 0.30, 0.065))   # legs lying side by side on the floor
    leg_inertia = np.diag(p.get("leg_inertia", (0.0018, 0.0018, 0.00003)))
    for k in range(n_legs(p)):
        if leg_xforms is not None:
            x = leg_xforms[k]
        else:
            x = wp.transform(wp.vec3(rest_x, round(rest_y0 + rest_dy * k, 3), p["collar_r"] + 0.001),
                             quat_axis_angle((0, 1, 0), math.pi / 2))
        b = builder.add_body(xform=x, mass=p["mass_leg"], com=wp.vec3(0.0, 0.0, round(p["leg_len"] * 0.55, 4)),
                             inertia=wp.mat33(*leg_inertia.flatten()), label=L(f"leg{k}"), lock_inertia=True)
        h.legs.append(b)
        add_shape("convex_hull", b, f"leg{k}_shaft", tf((0, 0, 0)), lcfg, mj_attrs(condim=6), mesh=shaft)
        add_shape("cylinder", b, f"leg{k}_collar", tf((0, 0, z0 + p["collar_t"] / 2)), lcfg, mj_attrs(condim=6),
                  radius=p["collar_r"], half_height=p["collar_t"] / 2)
        if stub:
            add_shape("cylinder", b, f"leg{k}_stub", tf((0, 0, z0 + p["collar_t"] + p["stub_len"] / 2)), cfg,
                      mj_attrs(contype=1 | thread_bit, conaffinity=1 | thread_bit),
                      radius=stub_radius if stub_radius is not None else p["stub_r"] - p["clear"] / 2,
                      half_height=p["stub_len"] / 2)
        h.sites[f"leg{k}_tip"] = builder.add_site(b, xform=tf((0, 0, z0 + p["collar_t"] + p["stub_len"])),
                                                  label=L(f"leg{k}_tip"), scale=(0.003, 0.003, 0.003))
        h.sites[f"leg{k}_foot"] = builder.add_site(b, label=L(f"leg{k}_foot"), scale=(0.003, 0.003, 0.003))
    return h
