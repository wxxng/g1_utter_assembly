"""Shared geometry helpers for the procedural furniture assets (all collision shapes convex)."""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

from .hull import convex_hull


def zrot(a: float) -> wp.quat:
    return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(a))


def tf(pos, q=None) -> wp.transform:
    return wp.transform(wp.vec3(*map(float, pos)), q if q is not None else wp.quat_identity())


def cone_points(r0, r1, h, n=32, z0=0.0) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([np.c_[r0 * np.cos(a), r0 * np.sin(a), np.full(n, z0)],
                           np.c_[r1 * np.cos(a), r1 * np.sin(a), np.full(n, z0 + h)]])


def profile_points(rz, n=32) -> np.ndarray:
    """Points of a solid of revolution about z through the (radius, z) profile rz."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] for r, z in rz])


def hull_mesh(points) -> newton.Mesh:
    v, f = convex_hull(np.asarray(points, float))
    return newton.Mesh(v.astype(np.float32), f.flatten(), compute_inertia=False)


def prism_mesh(poly_xy, z0, z1) -> newton.Mesh:
    """Convex prism over the convex hull of the 2D points poly_xy, from z0 to z1."""
    return hull_mesh([(x, y, z) for x, y in poly_xy for z in (z0, z1)])


def rect_minus_holes(hx, hy, holes) -> list:
    """Boxes (x0, x1, y0, y1) tiling the rectangle [-hx, hx] x [-hy, hy] minus axis-aligned holes (x0, x1, y0, y1)."""
    holes = [(max(a, -hx), min(b, hx), max(c, -hy), min(d, hy)) for a, b, c, d in holes]
    xs = sorted({-hx, hx, *[v for h in holes for v in h[:2]]})
    ys = sorted({-hy, hy, *[v for h in holes for v in h[2:]]})
    free = lambda x, y: not any(a < x < b and c < y < d for a, b, c, d in holes)
    rows = []                                           # per y interval: merged x runs
    for j in range(len(ys) - 1):
        yc = (ys[j] + ys[j + 1]) / 2
        runs, start = [], None
        for i in range(len(xs) - 1):
            if free((xs[i] + xs[i + 1]) / 2, yc):
                start = xs[i] if start is None else start
            elif start is not None:
                runs.append((start, xs[i]))
                start = None
        if start is not None:
            runs.append((start, xs[-1]))
        rows.append(runs)
    out, open_ = [], {}                                 # merge equal runs of adjacent rows
    for j, runs in enumerate(rows + [[]]):
        for run in list(open_):
            if run not in runs:
                out.append((run[0], run[1], open_.pop(run), ys[j]))
        for run in runs:
            open_.setdefault(run, ys[j])
    return out


def add_bore_ring(builder, body, X_block_local: wp.transform, r_in, r_out, depth, *, nseg=16, axis_down=False, cfg=None,
                  attrs=None, label="bore"):
    """Ring of nseg boxes forming a round bore of radius r_in (wall out to r_out) and length depth.

    X_block_local: frame of the bore mouth in the body frame; the bore runs along +z of that frame, or along -z
    when axis_down. Returns the shape ids."""
    ids = []
    t = r_out - r_in
    seg_w = 2 * r_out * math.tan(math.pi / nseg)
    rc = r_in + t / 2
    zc = -depth / 2 if axis_down else depth / 2
    for j in range(nseg):
        th = 2 * math.pi * j / nseg
        X = X_block_local * tf((rc * math.cos(th), rc * math.sin(th), zc), zrot(th))
        ids.append(builder.add_shape_box(body, xform=X, hx=t / 2, hy=seg_w / 2, hz=depth / 2, cfg=cfg,
                                         label=f"{label}_{j}", custom_attributes=attrs))
    return ids


def box_inertia(m, sx, sy, sz) -> np.ndarray:
    return m / 12 * np.diag([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy])


def cyl_inertia(m, r, h) -> np.ndarray:
    return np.diag([m * (3 * r * r + h * h) / 12] * 2 + [m * r * r / 2])
