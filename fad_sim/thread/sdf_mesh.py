"""Continuous thread meshes for Newton's SDF / hydroelastic contacts (the A/B against the convex pieces).

The convex-piece thread (convex.py) is what MuJoCo/MJWarp can collide. Newton's own pipeline can also
collide non-convex meshes through signed distance fields, so here the same thread is one watertight mesh
per part, with the same profile (radii, flank half-widths, clearances, pitch) as convex.profile():

  male   : threaded stub, ridge centred on z = pitch * theta / 2pi, capped at both ends
  female : boss tube with a threaded bore (ridge half a pitch further up), outer cylinder boss_r, capped

Mesh edges follow the helix: every theta column holds the four edges of each ridge turn exactly. At the free end
(the lead) the ridge narrows along the helix to a wedge over the last 20 deg, as the last convex piece does. The
earlier lead, a height fade over half a pitch in z, left a flat ledge at the mouth that legs stalled on (0-3 mm
deep, 192 of 576 G1 cases; sdfdiag6_3356397, 933f5e8). Meshes are in the part frame:
male along +z from the stub base, female along +z (into the socket) from the mouth.
SDFs need CUDA (wp.Volume), so the A/B backends only build on a GPU.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from ..assets.utter import UtterHandles, add_utter, ensure_mujoco_attributes, load_params, mj_attrs, shape_cfg
from .convex import THREAD_FRICTION, THREAD_SOLREF, helix_poses, profile

SEG = math.radians(20.0)       # length of the lead wedge: one convex piece (add_convex_threads seg_deg)
TAU = 2 * math.pi


def _threaded_wall(pitch, a, b, r_root, r_crest, L, zoff, wedge_hi, n_theta, flip):
    """(vertices, faces, bottom ring ids, top ring ids, column angles) of one threaded tube wall."""
    poses = helix_poses(pitch, SEG, a, 0.0, L, zoff)
    lo, hi = poses[0][1] - SEG / 2, poses[-1][1] + SEG / 2          # unwrapped angle range of the ridge
    zc = lambda T: pitch * T / TAU + zoff
    eps = 2e-5                                                      # keep the blunt end inside the part
    if wedge_hi:
        lo = max(lo, (a + eps - zoff) * TAU / pitch)
    else:
        hi = min(hi, (L - a - eps - zoff) * TAU / pitch)
    width = lambda T: np.clip(((hi - T) if wedge_hi else (T - lo)) / SEG, 0.0, 1.0)
    tip = hi if wedge_hi else lo; knee = tip - SEG if wedge_hi else tip + SEG; blunt = lo if wedge_hi else hi
    special = np.array([tip, knee, blunt]) % TAU
    grid = np.arange(n_theta) * TAU / n_theta
    gap = np.abs((grid[:, None] - special[None] + math.pi) % TAU - math.pi).min(1)
    th = np.sort(np.concatenate([grid[gap > 0.3 * TAU / n_theta], special])); N = len(th)
    V, F, bottom, top, col = [], [], [], [], []

    def add(r, t, z):
        V.append((r * math.cos(t), r * math.sin(t), z)); return len(V) - 1
    for t in th:                                                    # col[j][n] = ids of (root-, crest-, crest+, root+)
        ridges = {}
        bottom.append(add(r_root, t, 0.0)); top.append(add(r_root, t, L))
        for n in range(math.floor((lo - t) / TAU) - 1, math.ceil((hi - t) / TAU) + 2):
            T = t + n * TAU
            if not lo - 1e-9 <= T <= hi + 1e-9:
                continue
            z, w = zc(T), float(width(T))
            if abs(T - tip) < 1e-9:
                r, c = add(r_root, t, z), add(r_crest, t, z); ridges[n] = (T, [r, c, c, r])
            else:
                ridges[n] = (T, [add(r_root, t, z - a * w), add(r_crest, t, z - b * w), add(r_crest, t, z + b * w), add(r_root, t, z + a * w)])
        col.append(ridges)

    def chain(j, shift, side):
        """Bottom-to-top (id, label) list of column j seen from the strip on its side (+1: strip at larger theta)."""
        out = [(bottom[j], "bottom")]
        for n in sorted(col[j]):
            T, ids = col[j][n]
            if (T < hi - 1e-9) if side > 0 else (T > lo + 1e-9):     # the ridge continues into this strip
                out += [(i, (n + shift, k)) for k, i in enumerate(ids)]
            else:                                                   # the ridge ends here: only its root points remain
                out += [(i, None) for i in ([ids[0]] if ids[0] == ids[3] else [ids[0], ids[3]])]
        return out + [(top[j], "top")]

    def tri(*t):
        if len(set(t)) == 3:
            F.append(t[::-1] if flip else t)
    z_of = lambda i: V[i][2]
    for j in range(N):
        k = (j + 1) % N; A, B = chain(j, 0, +1), chain(k, -1 if k == 0 else 0, -1)
        where = {lab: i for i, (_, lab) in enumerate(B) if lab is not None}
        ia = ib = 0
        for i in range(1, len(A)):
            if A[i][1] is None or A[i][1] not in where:
                assert A[i][1] is None, A[i][1]
                continue
            m = where[A[i][1]]
            while ia < i or ib < m:                                 # zip the two chains between matching edges
                if ib == m or (ia < i and z_of(A[ia + 1][0]) <= z_of(B[ib + 1][0])):
                    tri(A[ia][0], B[ib][0], A[ia + 1][0]); ia += 1
                else:
                    tri(A[ia][0], B[ib][0], B[ib + 1][0]); ib += 1
    for ridges in col:                                              # flat face closing the blunt end
        for T, q in ridges.values():
            if abs(T - blunt) < 1e-9:
                for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                    tri(*(t if blunt == lo else t[::-1]))
    return V, F, bottom, top, th


def male_thread_mesh(p, pr, n_theta=144):
    V, F, bot, top, th = _threaded_wall(p["pitch"], pr["a"], pr["b"], pr["m_root"], pr["m_crest"], p["stub_len"], 0.0, True, n_theta, False)
    c0 = len(V); V += [(0, 0, 0), (0, 0, p["stub_len"])]; N = len(th)
    for j in range(N):
        k = (j + 1) % N; F += [(c0, bot[k], bot[j]), (c0 + 1, top[j], top[k])]
    return np.array(V, np.float32), np.array(F, np.int32)


def female_thread_mesh(p, pr, n_theta=144):
    L, Ro = p["sock_depth"], p["boss_r"]
    V, F, bot, top, th = _threaded_wall(p["pitch"], pr["a"], pr["b"], pr["f_root"], pr["f_crest"], L, p["pitch"] / 2, False, n_theta, True)
    n = len(V); N = len(th)
    V += [(Ro * math.cos(t), Ro * math.sin(t), z) for z in (0.0, L) for t in th]
    for j in range(N):
        k = (j + 1) % N; b0, b1, t0, t1 = n + j, n + k, n + N + j, n + N + k
        F += [(b0, b1, t1), (b0, t1, t0), (bot[j], b1, b0), (bot[j], bot[k], b1), (top[j], t0, t1), (top[j], t1, top[k])]
    return np.array(V, np.float32), np.array(F, np.int32)


def mesh_check(V, F):
    """(signed volume, Euler characteristic, every edge shared by exactly 2 faces)."""
    vol = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return vol, len(V) - len(cnt) + len(F), bool(np.all(cnt == 2))


SDF_RESOLUTION = 256           # voxels along the longest mesh axis: 0.207 mm on the 52 mm female tube (measured,
                               # w1_g1ab sdfdiag_3356397), ~0.12 mm on the male stub. 512 did not seat more legs.
SDF_NARROW_BAND = (-0.002, 0.002)
SDF_GAP = 0.0005               # contact detection distance [m]
HYDRO_KH = 1.0e11              # hydroelastic stiffness [Pa/m]; Newton's nut_bolt_hydro uses 1e11 (1e10 left it cocked)

_MESH_CACHE = {}


def thread_meshes(p, pr, resolution=SDF_RESOLUTION):
    """(male, female) newton.Mesh with SDFs, built once per process and resolution (needs CUDA)."""
    key = (resolution, tuple(sorted(pr.items())))
    if key not in _MESH_CACHE:
        Vm, Fm = male_thread_mesh(p, pr)
        Vf, Ff = female_thread_mesh(p, pr)
        male, female = newton.Mesh(Vm, Fm.flatten()), newton.Mesh(Vf, Ff.flatten())
        for mesh in (male, female):     # mesh SDFs are attached to the mesh (wp.Volume)
            mesh.build_sdf(max_resolution=resolution, narrow_band_range=SDF_NARROW_BAND, margin=SDF_GAP)
        _MESH_CACHE[key] = (male, female)
    return _MESH_CACHE[key]


def build_utter_sdf(builder: newton.ModelBuilder, *, hydroelastic=False, params=None, ground=False,
                    sdf_resolution=SDF_RESOLUTION, kh=HYDRO_KH, legs=None, sockets=None, **utter_kw) -> UtterHandles:
    """UTTER with continuous SDF thread meshes instead of convex pieces (stub and bore boxes left out).

    Only the threads are SDF meshes; the plate, rims, ribs, bosses, leg shafts and collars stay primitives /
    convex hulls (the Play2Perfect split: SDF only where the fit needs it). legs, sockets: indices that get a
    thread (default all four), so a world screwing leg j into socket k carries one SDF pair.
    Contact solref is THREAD_SOLREF as on the convex pieces (hydroelastic contacts take their stiffness from kh).
    """
    ensure_mujoco_attributes(builder)
    p = params or load_params()
    pr = profile(p)
    h = add_utter(builder, p, ground=ground, stub=False, bore=False, **utter_kw)
    cfg = shape_cfg(builder, friction=THREAD_FRICTION)
    cfg.gap = SDF_GAP
    cfg.is_hydroelastic = hydroelastic
    cfg.kh = kh
    male, female = thread_meshes(p, pr, sdf_resolution)
    attrs = mj_attrs(condim=3, solref=THREAD_SOLREF, contype=1, conaffinity=1)
    z_stub = p["leg_len"] + p["collar_t"]
    for j, leg in enumerate(h.legs):
        if legs is not None and j not in legs:
            continue
        h.shapes[f"leg{j}_thread"] = builder.add_shape_mesh(leg, xform=wp.transform(wp.vec3(0.0, 0.0, z_stub), wp.quat_identity()),
                                                            mesh=male, cfg=cfg, label=f"leg{j}_thread", custom_attributes=attrs)
    bx, by = p["boss_xy"]
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        if sockets is not None and k not in sockets:
            continue
        h.shapes[f"sock{k}_thread"] = builder.add_shape_mesh(
            h.top, xform=wp.transform(wp.vec3(sx * bx, sy * by, -p["boss_h"]), wp.quat_identity()), mesh=female, cfg=cfg,
            label=f"sock{k}_thread", custom_attributes=attrs)
    return h
