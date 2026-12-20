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
from .convex import THREAD_FRICTION, THREAD_SOLREF, profile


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
