"""Warp kernels for the MjWarp backend: per-step contact statistics and the on-device
torque + push controller used by the throughput bench (no host sync between launches)."""
import math

import warp as wp


@wp.kernel
def contact_reduce(nacon: wp.array(dtype=int), dist: wp.array(dtype=float), worldid: wp.array(dtype=int),
                   geom: wp.array(dtype=wp.vec2i), mask: wp.array(dtype=int),
                   min_all: wp.array(dtype=float), min_mask: wp.array(dtype=float), count: wp.array(dtype=int)):
    i = wp.tid()
    if i >= nacon[0]:
        return
    w = worldid[i]
    dd = dist[i]
    wp.atomic_min(min_all, w, dd)
    g = geom[i]
    if g[0] >= 0 and g[1] >= 0:
        if mask[g[0]] != 0 or mask[g[1]] != 0:
            wp.atomic_min(min_mask, w, dd)
    wp.atomic_add(count, w, 1)


@wp.kernel
def world_reduce(overflow: wp.array(dtype=int), count: wp.array(dtype=int), ncon_max: wp.array(dtype=int),
                 ovf_steps: wp.array(dtype=int), ovf_bits: wp.array(dtype=int)):
    w = wp.tid()
    o = overflow[w]
    if o != 0:
        ovf_steps[w] = ovf_steps[w] + 1
        ovf_bits[w] = ovf_bits[w] | o
        overflow[w] = 0
    ncon_max[w] = wp.max(ncon_max[w], count[w])
    count[w] = 0


@wp.kernel
def torque_push(xmat: wp.array2d(dtype=wp.mat33), cvel: wp.array2d(dtype=wp.spatial_vector),
                sock: wp.array(dtype=int), leg: wp.array(dtype=int), push: float,
                xfrc: wp.array2d(dtype=wp.spatial_vector)):
    """Same law as tests/test_convex_thread.py: tau = clip(0.12 + 0.004 (2 pi - spin), -0.3, 0.3)."""
    w = wp.tid()
    R = xmat[w, sock[w]]
    z = wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    v = cvel[w, leg[w]]
    spin = wp.dot(wp.vec3(v[0], v[1], v[2]), z)
    tau = wp.clamp(0.12 + 0.004 * (2.0 * wp.static(math.pi) - spin), -0.3, 0.3)
    xfrc[w, leg[w]] = wp.spatial_vector(push * z, tau * z)
