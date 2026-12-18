"""Convex hull of a small point set, without scipy (thread pieces have 8 points, the leg shaft 64).

Newton's CONVEX_MESH shapes need triangle faces; MuJoCo would rebuild the hull from the
vertices anyway, so these faces only matter for Newton's own collision pipeline.
"""
import itertools

import numpy as np


def convex_hull(points, eps=1e-9):
    """Return (vertices, faces) of the convex hull of `points` (N x 3), faces wound outward."""
    p = np.asarray(points, dtype=np.float64)
    scale = max(float(np.ptp(p, axis=0).max()), 1e-12)
    tol = eps * scale
    planes = {}
    for i, j, k in itertools.combinations(range(len(p)), 3):
        n = np.cross(p[j] - p[i], p[k] - p[i])
        ln = np.linalg.norm(n)
        if ln < tol * scale:
            continue
        n /= ln
        d = p @ n - p[i] @ n
        if d.max() <= tol:
            pass
        elif d.min() >= -tol:
            n, d = -n, -d
        else:
            continue
        on = tuple(np.flatnonzero(np.abs(d) <= tol))
        planes.setdefault(on, n)
    used, faces = sorted({v for on in planes for v in on}), []
    remap = {v: i for i, v in enumerate(used)}
    for on, n in planes.items():
        q = p[list(on)]
        c = q.mean(0)
        u = q[0] - c
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        ang = np.arctan2((q - c) @ w, (q - c) @ u)
        ring = [on[t] for t in np.argsort(ang)]          # counter-clockwise about the outward normal
        for t in range(1, len(ring) - 1):
            faces.append((remap[ring[0]], remap[ring[t]], remap[ring[t + 1]]))
    return p[used], np.array(faces, dtype=np.int32)
