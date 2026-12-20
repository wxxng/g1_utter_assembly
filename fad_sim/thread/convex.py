"""Convex-piece thread contact for the Newton UTTER asset ("convex" coupling mode).

Port of g1_utter/thread_convex.py to Newton ModelBuilder, with the same numbers:
20 deg pieces, a lead wedge on the free end of each ridge, 0.3 mm radial and 0.2 mm axial clearance,
thread contact solref 0.0015 s (dt 1 ms), friction 0.3, condim 3, and thread pieces that only collide
with thread pieces, the stub core and the bore wall (MuJoCo contype/conaffinity bit THREAD_BIT).

Each ridge piece is the convex hull of 8 points; every piece of a ridge has the same shape (a helix is
invariant under rotate + advance), so each side needs one mesh, placed once per 20 deg of helix.

    builder = newton.ModelBuilder()
    h = build_utter_convex(builder)          # table + legs + floor + threads, one world
    model = builder.finalize()
    solver = newton.solvers.SolverMuJoCo(model, **SOLVER_KW)

The solver settings that the thread numbers were tuned with (g1_utter: implicitfast, elliptic cone,
impratio 10, dt 1 ms, nconmax 1024, njmax 3072) are in SOLVER_KW and DT.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from ..assets.utter import MASK_DOMAIN, UtterHandles, add_utter, ensure_mujoco_attributes, load_params, mj_attrs, shape_cfg
from ..assets.hull import convex_hull

THREAD_BIT = 8
THREAD_FRICTION = (0.3, 0.005, 0.0001)
THREAD_SOLREF = (0.0015, 1.0)
DT = 0.001                     # dt 2 ms with these stiff contacts lets a leg come out (g1_utter/thread_convex.py)
# multiccd: MuJoCo 3.12 default (on in the MJCF reference); Newton turns it off unless asked.
# njmax: an elliptic condim-3 contact takes 3 constraint rows, so 1024 contacts need up to 3072 rows. njmax 1024
# overflowed ~250 times per G1 run on MJWarp (933f5e8, w1_g1ab_3356397); g1_utter/env_touch.py uses 2048.
SOLVER_KW = dict(integrator="implicitfast", cone="elliptic", impratio=10.0, nconmax=1024, njmax=3072,
                 enable_multiccd=True)


def unify_mask_domain(model: newton.Model, domain: int = MASK_DOMAIN) -> None:
    """Put every shape with authored MuJoCo masks into one collision_mask_domain.

    SolverMuJoCo keeps authored contype/conaffinity only when all colliding shapes share one domain, and
    ModelBuilder.replicate() gives each copy a new domain id (newton 1.6.1), so a multi-world model would
    otherwise get masks regenerated from collision groups, and thread pieces would collide with everything.
    Only call this when all authored masks are meant to work together (true for fad_sim assets).
    """
    attr = getattr(getattr(model, "mujoco", None), "collision_mask_domain", None)
    if attr is None:
        return
    dom = attr.numpy()
    dom[dom >= 0] = domain
    attr.assign(dom)


def make_solver(model: newton.Model, *, cpu: bool = False, unify_masks: bool = True, **kw) -> newton.solvers.SolverMuJoCo:
    """SolverMuJoCo with the settings the thread numbers were tuned with.

    unify_masks: see unify_mask_domain (needed after replicate()).

    cpu=True (use_mujoco_cpu): newton 1.6.1 rewrites body_inertia/body_iquat of the compiled MjModel
    (principal axes in another order) without rebuilding the body BVHs, which are stored in the inertial
    frame. MuJoCo's CPU midphase then culls real contacts (the top's BVH is turned 90 deg: no leg-top
    contact at all). Midphase is turned off on this path; MJWarp's broadphase does not use those BVHs.
    """
    import mujoco

    if unify_masks:
        unify_mask_domain(model)
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=cpu, **{**SOLVER_KW, **kw})
    if cpu:
        solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    return solver


def profile(p: dict, radial_clear=0.0003, axial_clear=0.0002, flank_frac=0.15) -> dict:
    """Radii and axial half-widths (root, crest) of the male and female ridges (as g1_utter)."""
    pitch = p["pitch"]
    m_root = p["stub_r"] - 0.002
    f_root = p["sock_r"]
    m_crest = f_root - radial_clear
    f_crest = m_root + radial_clear
    h = m_crest - m_root
    f = flank_frac * pitch
    a = pitch / 4 - axial_clear / 2 + f * (f_root - m_root) / (2 * h)
    b = a - f
    return dict(m_root=m_root, m_crest=m_crest, f_root=f_root, f_crest=f_crest, a=a, b=b, h=h)


def piece_points(pitch, r_in, r_out, a_in, a_out, seg, point=0, tip=0.02) -> np.ndarray:
    """8 points of one ridge segment centred on angle 0, axis +z (point=+1/-1: wedge at that end)."""
    pts = []
    for th in (-seg / 2, seg / 2):
        dz = pitch * th / (2 * math.pi)
        f = tip if point * th > 0 else 1.0
        for r, a in ((r_in, a_in), (r_out, a_out)):
            for s in (-1, 1):
                pts.append([r * math.cos(th), r * math.sin(th), dz + s * a * f])
    return np.array(pts)


def helix_poses(pitch, seg, a, z0, z1, zoff) -> list[tuple[float, float]]:
    """(z, angle) of the pieces of the helix z = pitch * angle / 2pi + zoff that fit inside [z0, z1]."""
    out = []
    n0 = math.floor((z0 - zoff) / pitch * 2 * math.pi / seg) - 1
    n1 = math.ceil((z1 - zoff) / pitch * 2 * math.pi / seg) + 1
    for n in range(n0, n1 + 1):
        th = n * seg
        z = pitch * th / (2 * math.pi) + zoff
        if z0 + a <= z <= z1 - a:
            out.append((z, th))
    return out


def _mesh(points) -> newton.Mesh:
    v, f = convex_hull(points)
    return newton.Mesh(v.astype(np.float32), f.flatten(), compute_inertia=False)


def add_convex_threads(builder: newton.ModelBuilder, h: UtterHandles, *, seg_deg=20.0, radial_clear=0.0003,
                       axial_clear=0.0002, lead=True, solref=THREAD_SOLREF, label_prefix: str = "",
                       legs=None, sockets=None) -> dict:
    """Add male ridge pieces to each leg and female ridge pieces to each socket of the top.

    The UTTER part must have been added with stub_radius = profile()["m_root"] and thread_bit = THREAD_BIT
    (build_utter_convex does both). legs, sockets: indices to thread (default all four); a world that screws
    one leg into one socket only needs that pair.
    """
    p = h.params
    pitch = p["pitch"]
    pr = profile(p, radial_clear, axial_clear)
    seg = math.radians(seg_deg)
    emb = 0.0005                                          # bury the ridge root in its part
    meshes = {
        "male": _mesh(piece_points(pitch, pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg)),
        "female": _mesh(piece_points(pitch, pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg)),
    }
    if lead:   # wedge ends: male ridge at the tip (+angle end), female ridge at the mouth (-angle end)
        meshes["male_end"] = _mesh(piece_points(pitch, pr["m_root"] - emb, pr["m_crest"], pr["a"], pr["b"], seg, point=+1))
        meshes["female_end"] = _mesh(piece_points(pitch, pr["f_root"] + emb, pr["f_crest"], pr["a"], pr["b"], seg, point=-1))
    cfg = shape_cfg(builder, friction=THREAD_FRICTION)
    attrs = mj_attrs(condim=3, solref=solref, contype=THREAD_BIT, conaffinity=THREAD_BIT, group=3)
    L = lambda s: label_prefix + s
    zq = lambda th: wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(th))

    z_stub = p["leg_len"] + p["collar_t"]
    counts = {}
    for j, leg in enumerate(h.legs):
        if legs is not None and j not in legs:
            continue
        poses = helix_poses(pitch, seg, pr["a"], 0.0, p["stub_len"], 0.0)
        for i, (z, th) in enumerate(poses):
            mesh = meshes["male_end"] if lead and i == len(poses) - 1 else meshes["male"]
            lbl = f"leg{j}_thr{i}"
            h.shapes[lbl] = builder.add_shape_convex_hull(
                leg, xform=wp.transform(wp.vec3(0.0, 0.0, z_stub + z), zq(th)), mesh=mesh, cfg=cfg,
                label=L(lbl), custom_attributes=attrs)
        counts[f"leg{j}"] = len(poses)
    bx, by = p["boss_xy"]
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    for k, (sx, sy) in enumerate(corners):
        if sockets is not None and k not in sockets:
            continue
        # socket k sits at (sx*bx, sy*by, -boss_h) in the top frame; its +z (into the socket) is the top's +z.
        # Female helix half a pitch from the male one so the ridges interleave at zero relative yaw.
        poses = helix_poses(pitch, seg, pr["a"], 0.0, p["sock_depth"], pitch / 2)
        for i, (z, th) in enumerate(poses):
            mesh = meshes["female_end"] if lead and i == 0 else meshes["female"]
            lbl = f"sock{k}_thr{i}"
            h.shapes[lbl] = builder.add_shape_convex_hull(
                h.top, xform=wp.transform(wp.vec3(sx * bx, sy * by, -p["boss_h"] + z), zq(th)), mesh=mesh,
                cfg=cfg, label=L(lbl), custom_attributes=attrs)
        counts[f"socket{k}"] = len(poses)
    return dict(profile=pr, pieces=counts)


def build_utter_convex(builder: newton.ModelBuilder | None = None, params: dict | None = None, *, seg_deg=20.0,
                       radial_clear=0.0003, axial_clear=0.0002, lead=True, solref=THREAD_SOLREF, ground=True,
                       label_prefix: str = "", legs=None, sockets=None, **utter_kw):
    """UTTER table + four legs + convex threads (+ floor). Returns (builder, handles, thread_info)."""
    builder = builder or newton.ModelBuilder()
    ensure_mujoco_attributes(builder)
    p = params or load_params()
    pr = profile(p, radial_clear, axial_clear)
    h = add_utter(builder, p, ground=ground, stub_radius=pr["m_root"], thread_bit=THREAD_BIT,
                  label_prefix=label_prefix, **utter_kw)
    info = add_convex_threads(builder, h, seg_deg=seg_deg, radial_clear=radial_clear, axial_clear=axial_clear,
                              lead=lead, solref=solref, label_prefix=label_prefix, legs=legs, sockets=sockets)
    return builder, h, info
