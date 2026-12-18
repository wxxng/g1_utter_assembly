"""Continuous thread meshes for Newton's SDF / hydroelastic contacts (the A/B against the convex pieces).

The convex-piece thread (convex.py) is what MuJoCo/MJWarp can collide. Newton's own pipeline can also
collide non-convex meshes through signed distance fields, so here the same thread is one watertight mesh
per part, with the same profile (radii, flank half-widths, clearances, pitch) as convex.profile():

  male   : threaded stub, surface r(theta, z) = core + ridge(z - pitch * theta / 2pi), capped at both ends
  female : boss tube with a threaded bore, inner surface r(theta, z), outer cylinder boss_r, capped

The ridge fades in over half a pitch at the free ends (the lead). Meshes are in the part frame:
male along +z from the stub base, female along +z (into the socket) from the mouth.
SDFs need CUDA (wp.Volume), so the A/B backends only build on a GPU.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from ..assets.utter import UtterHandles, add_utter, ensure_mujoco_attributes, load_params, mj_attrs, shape_cfg
from .convex import THREAD_FRICTION, profile


def _ridge(u, pitch, a, b):
    """0..1 ridge height at axial phase u (ridge centred on u = 0 mod pitch): crest |u| <= b, flank to |u| = a."""
    v = np.abs((u + pitch / 2) % pitch - pitch / 2)
    return np.clip((a - v) / max(a - b, 1e-12), 0.0, 1.0)


def _fade(z, z0, z1, ramp):
    return np.clip(np.minimum(z - z0, z1 - z) / ramp, 0.0, 1.0)


def _tube_faces(nt, nz, offset=0, flip=False):
    """Quads of a (nz x nt) grid wrapped in theta, as triangles."""
    f = []
    for i in range(nz - 1):
        for j in range(nt):
            a = offset + i * nt + j; b = offset + i * nt + (j + 1) % nt
            c = a + nt; d = b + nt
            f += [(a, b, d), (a, d, c)] if not flip else [(a, d, b), (a, c, d)]
    return f


def male_thread_mesh(p, pr, n_theta=96, dz=0.00015):
    pitch, L = p["pitch"], p["stub_len"]
    nz = int(math.ceil(L / dz)) + 1
    z = np.linspace(0.0, L, nz)
    th = np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)
    Z, TH = np.meshgrid(z, th, indexing="ij")
    hgt = _ridge(Z - pitch * TH / (2 * math.pi), pitch, pr["a"], pr["b"]) * _fade(Z, 0.0, L, pitch / 2)
    R = pr["m_root"] + (pr["m_crest"] - pr["m_root"]) * hgt
    V = np.stack([R * np.cos(TH), R * np.sin(TH), Z], -1).reshape(-1, 3)
    F = _tube_faces(n_theta, nz)                               # outward: counter-clockwise seen from outside
    c0 = len(V); c1 = c0 + 1
    V = np.vstack([V, [0, 0, 0], [0, 0, L]])
    top = (nz - 1) * n_theta
    for j in range(n_theta):
        F.append((c0, (j + 1) % n_theta, j))                    # bottom cap faces -z
        F.append((c1, top + j, top + (j + 1) % n_theta))       # top cap faces +z
    return V.astype(np.float32), np.array(F, np.int32)


def female_thread_mesh(p, pr, n_theta=96, dz=0.00015):
    pitch, L, Ro = p["pitch"], p["sock_depth"], p["boss_r"]
    nz = int(math.ceil(L / dz)) + 1
    z = np.linspace(0.0, L, nz)
    th = np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)
    Z, TH = np.meshgrid(z, th, indexing="ij")
    hgt = _ridge(Z - pitch * TH / (2 * math.pi) - pitch / 2, pitch, pr["a"], pr["b"]) * _fade(Z, 0.0, L, pitch / 2)
    R = pr["f_root"] - (pr["f_root"] - pr["f_crest"]) * hgt
    inner = np.stack([R * np.cos(TH), R * np.sin(TH), Z], -1).reshape(-1, 3)
    outer = np.stack([Ro * np.cos(TH), Ro * np.sin(TH), Z], -1).reshape(-1, 3)
    n = len(inner)
    V = np.vstack([inner, outer])
    F = _tube_faces(n_theta, nz, 0, flip=True)                 # bore surface faces the axis
    F += _tube_faces(n_theta, nz, n)
    top = (nz - 1) * n_theta
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        F += [(j, n + j1, n + j), (j, j1, n + j1)]                                       # mouth annulus, -z
        F += [(top + j, n + top + j, n + top + j1), (top + j, n + top + j1, top + j1)]   # floor annulus, +z
    return V.astype(np.float32), np.array(F, np.int32)


def mesh_check(V, F):
    """(signed volume, Euler characteristic, every edge shared by exactly 2 faces)."""
    vol = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return vol, len(V) - len(cnt) + len(F), bool(np.all(cnt == 2))


def build_utter_sdf(builder: newton.ModelBuilder, *, hydroelastic=False, params=None, ground=False, sdf_resolution=256,
                    kh=1.0e10, **utter_kw) -> UtterHandles:
    """UTTER with continuous SDF thread meshes instead of convex pieces (stub and bore boxes left out)."""
    ensure_mujoco_attributes(builder)
    p = params or load_params()
    pr = profile(p)
    h = add_utter(builder, p, ground=ground, stub=False, bore=False, **utter_kw)
    cfg = shape_cfg(builder, friction=THREAD_FRICTION)
    cfg.gap = 0.0005
    cfg.is_hydroelastic = hydroelastic
    cfg.kh = kh
    Vm, Fm = male_thread_mesh(p, pr)
    Vf, Ff = female_thread_mesh(p, pr)
    male, female = newton.Mesh(Vm, Fm.flatten()), newton.Mesh(Vf, Ff.flatten())
    for mesh in (male, female):         # mesh SDFs are attached to the mesh (needs CUDA: wp.Volume)
        mesh.build_sdf(max_resolution=sdf_resolution, narrow_band_range=(-0.002, 0.002), margin=cfg.gap)
    attrs = mj_attrs(condim=3, contype=1, conaffinity=1)
    z_stub = p["leg_len"] + p["collar_t"]
    for j, leg in enumerate(h.legs):
        h.shapes[f"leg{j}_thread"] = builder.add_shape_mesh(leg, xform=wp.transform(wp.vec3(0.0, 0.0, z_stub), wp.quat_identity()),
                                                            mesh=male, cfg=cfg, label=f"leg{j}_thread", custom_attributes=attrs)
    bx, by = p["boss_xy"]
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        h.shapes[f"sock{k}_thread"] = builder.add_shape_mesh(
            h.top, xform=wp.transform(wp.vec3(sx * bx, sy * by, -p["boss_h"]), wp.quat_identity()), mesh=female, cfg=cfg,
            label=f"sock{k}_thread", custom_attributes=attrs)
    return h
