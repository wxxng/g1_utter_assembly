"""Deepest contact penetration per world, read from MJWarp's contact list after every physics step (gate G4).

Three classes, each a subset of the next:
  ridge  : a thread ridge piece against a ridge piece (the number that decides whether a thread can skip)
  thread : any contact with a geom on the thread bit (ridges, leg core, bore walls), as fad_sim.bench on PR 3
  all    : every contact, also the loose legs resting on the floor
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .convex import THREAD_BIT

CLASSES = ("ridge", "thread", "all")


@wp.kernel
def deepest_kernel(nacon: wp.array[int], dist: wp.array[float], worldid: wp.array[int], geom: wp.array[wp.vec2i],
                   kind: wp.array[int], out: wp.array2d[float]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    w, d, g = worldid[i], dist[i], geom[i]
    wp.atomic_min(out, w, 2, d)
    if g[0] < 0 or g[1] < 0:
        return
    a, b = kind[g[0]], kind[g[1]]
    if a > 0 or b > 0:
        wp.atomic_min(out, w, 1, d)
    if a == 2 and b == 2:
        wp.atomic_min(out, w, 0, d)


@wp.kernel
def peak_kernel(tri: wp.array[int], con: wp.array[int], peak: wp.array[int]):
    peak[0] = wp.max(peak[0], tri[0])
    peak[1] = wp.max(peak[1], con[0])


def geom_kinds(mj_model) -> np.ndarray:
    """2 = ridge piece (thread bit only) or a whole SDF thread mesh, 1 = other geom on the thread bit, 0 = the rest."""
    ct = mj_model.geom_contype
    kind = np.where(ct == THREAD_BIT, 2, np.where(ct & THREAD_BIT, 1, 0)).astype(np.int32)
    for g in range(mj_model.ngeom):                    # sdf_mesh labels its meshes leg{j}_thread / sock{k}_thread
        if "_thread" in (mj_model.geom(g).name or ""):
            kind[g] = 2
    return kind


class PenetrationMeter:
    """accumulate() after each solver step (safe inside a captured graph), read_mm() to get and clear the maxima."""

    def __init__(self, solver, nworld, pipeline=None, contacts=None):
        self.d = solver.mjw_data
        self.device = self.d.contact.dist.device
        self.kind = wp.array(geom_kinds(solver.mj_model), dtype=int, device=self.device)
        self.out = wp.full((nworld, 3), 0.0, dtype=float, device=self.device)
        # Newton's own collision buffers (SDF backends): highest use against the size
        self.np = getattr(pipeline, "narrow_phase", None)
        if self.np is not None and self.np.triangle_pairs_count is None:
            self.np = None
        self.contacts = contacts
        self.peak = wp.zeros(2, dtype=int, device=self.device)

    def accumulate(self):
        c = self.d.contact
        wp.launch(deepest_kernel, dim=c.dist.shape[0], device=self.device,
                  inputs=[self.d.nacon, c.dist, c.worldid, c.geom, self.kind], outputs=[self.out])
        if self.np is not None:
            wp.launch(peak_kernel, dim=1, device=self.device,
                      inputs=[self.np.triangle_pairs_count, self.contacts.rigid_contact_count], outputs=[self.peak])

    def newton_buffers(self) -> dict | None:
        """Peak use and size of the triangle pair and contact buffers; "dropped" if either ran over."""
        if self.np is None:
            return None
        (tri, con), size = self.peak.numpy().tolist(), (self.np.triangle_pairs.shape[0], self.contacts.rigid_contact_max)
        return dict(triangle_pairs=[tri, size[0]], contacts=[con, size[1]], dropped=tri > size[0] or con > size[1])

    def read_mm(self) -> np.ndarray:
        """[nworld, 3] deepest penetration since the last read, mm (0 = none), columns CLASSES."""
        mm = -1000.0 * self.out.numpy()
        self.out.zero_()
        return mm


def dropped_contacts(solver) -> np.ndarray:
    """Per world: True if MJWarp ran out of contact or constraint space since the start (it only prints a warning)."""
    from mujoco_warp._src.types import OverflowType as O
    return (solver.mjw_data.overflow.numpy() & int(O.NEFC | O.NJMAX_NNZ | O.BROADPHASE | O.NARROWPHASE | O.CCD)) != 0


def summary(pen, ok) -> dict:
    """pen [T, N, 3] in mm, ok [N] worlds to count (no NaN)."""
    p = pen[:, ok]
    out = {}
    for c, name in enumerate(CLASSES):
        x = p[..., c]
        out[name] = dict(max_mm=float(x.max()), p99_mm=float(np.percentile(x, 99)),
                         median_world_max_mm=float(np.median(x.max(0)))) if x.size else None
    return out
