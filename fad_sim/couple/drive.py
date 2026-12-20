"""Scripted "hand" drive for coupling checks: hold a male part on a socket axis, push, turn, or hammer.

Per world w the drive acts on one male body (tip frame tip[w] on it) and one socket (frame sock[w] on host body
host[w]). Like fad_sim.thread.screw.HAND it is a PD on the tilt of the tip axis and on the lateral offset of the
male's centre of mass from the socket axis, plus
  push[w]   axial force [N] toward the seat
  spin[w]   target spin about the axis [rad/s] (speed loop, torque limit tau_max); 0 holds the yaw still
  pulse     optional hammer blows: every pulse_period s an axial force pulse_force [N] for pulse_len s
The reaction is not applied to the host (the host is held by gravity, the floor or a fixture). host[w] = -1 means a
fixed frame in the world (sock[w] is then a world pose): a hand that holds a part still, e.g. a leg on the floor.
depth[w] is the tip depth along the socket axis (0 at the mouth, > 0 inside).
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

import newton

HAND = dict(k_tilt=2.0, c_tilt=0.02, k_lat=200.0, c_lat=2.0, k_spin=0.05, tau_max=0.3)


@wp.kernel
def drive_kernel(body_q: wp.array[wp.transform], body_qd: wp.array[wp.spatial_vector], body_com: wp.array[wp.vec3],
                 male: wp.array[wp.int32], tip: wp.array[wp.transform], host: wp.array[wp.int32],
                 sock: wp.array[wp.transform], push: wp.array[float], spin_t: wp.array[float], on: wp.array[wp.int32],
                 k: wp.vec4, ks: wp.vec2, t: float, pulse: wp.vec3, update: int,
                 tau: wp.array[float], depth: wp.array[float], turns: wp.array[float], dt: float,
                 body_f: wp.array[wp.spatial_vector]):
    w = wp.tid()
    mb = male[w]
    hb = host[w]
    X_s = sock[w]
    om_h = wp.vec3(0.0)
    if hb >= 0:
        X_s = body_q[hb] * sock[w]
        om_h = wp.spatial_bottom(body_qd[hb])
    zs = wp.quat_rotate(wp.transform_get_rotation(X_s), wp.vec3(0.0, 0.0, 1.0))
    ps = wp.transform_get_translation(X_s)
    X_t = body_q[mb] * tip[w]
    pt = wp.transform_get_translation(X_t)
    zt = wp.quat_rotate(wp.transform_get_rotation(X_t), wp.vec3(0.0, 0.0, 1.0))
    depth[w] = wp.dot(pt - ps, zs)
    om = wp.spatial_bottom(body_qd[mb]) - om_h
    spin = wp.dot(om, zs)
    turns[w] = turns[w] + spin * dt / (2.0 * wp.pi)
    if update != 0:
        tau[w] = wp.clamp(ks[0] * (spin_t[w] - spin), -ks[1], ks[1])
    if on[w] == 0:
        body_f[mb] = wp.spatial_vector(wp.vec3(0.0), wp.vec3(0.0))
        return
    f = push[w]
    if pulse[0] > 0.0:
        ph = t - pulse[0] * wp.floor(t / pulse[0])
        if ph < pulse[2]:
            f = f + pulse[1]
    F = f * zs
    T = tau[w] * zs + k[0] * wp.cross(zt, zs) - k[1] * (om - spin * zs)
    r = wp.transform_point(body_q[mb], body_com[mb]) - ps
    v = wp.spatial_top(body_qd[mb])
    F = F - k[2] * (r - wp.dot(r, zs) * zs) - k[3] * (v - wp.dot(v, zs) * zs)
    body_f[mb] = wp.spatial_vector(F, T)


class Drive:
    def __init__(self, model, male, tip, host, sock, push, spin=0.0, pulse=(0.0, 0.0, 0.0), hand=None, update_every=5):
        """male, host: global body ids per entry; tip, sock: wp.transform per entry; push, spin: scalar or per entry.
        hand: gain overrides (HAND); update_every: physics steps per speed-loop update (1 for light parts)."""
        self.update_every = update_every
        self._i = 0
        dev = model.device
        n = len(male)
        h = dict(HAND, **(hand or {}))
        self.n, self.dev = n, dev
        self.male = wp.array(np.asarray(male, np.int32), dtype=wp.int32, device=dev)
        self.host = wp.array(np.asarray(host, np.int32), dtype=wp.int32, device=dev)
        self.tip = wp.array(tip, dtype=wp.transform, device=dev)
        self.sock = wp.array(sock, dtype=wp.transform, device=dev)
        self.push = wp.array(np.broadcast_to(np.asarray(push, np.float32), n).copy(), dtype=float, device=dev)
        self.spin = wp.array(np.broadcast_to(np.asarray(spin, np.float32), n).copy(), dtype=float, device=dev)
        self.on = wp.array(np.ones(n, np.int32), dtype=wp.int32, device=dev)
        self.k = wp.vec4(h["k_tilt"], h["c_tilt"], h["k_lat"], h["c_lat"])
        self.ks = wp.vec2(h["k_spin"], h["tau_max"])
        self.pulse = wp.vec3(*pulse)
        self.tau = wp.zeros(n, dtype=float, device=dev)
        self.depth = wp.zeros(n, dtype=float, device=dev)
        self.turns = wp.zeros(n, dtype=float, device=dev)

    def set(self, push=None, spin=None, on=None, pulse=None):
        if push is not None:
            self.push.assign(np.broadcast_to(np.asarray(push, np.float32), self.n).copy())
        if spin is not None:
            self.spin.assign(np.broadcast_to(np.asarray(spin, np.float32), self.n).copy())
        if on is not None:
            self.on.assign(np.broadcast_to(np.asarray(on, np.int32), self.n).copy())
        if pulse is not None:
            self.pulse = wp.vec3(*pulse)

    def apply(self, model, state, t, dt, update=None):
        if update is None:
            update = self._i % self.update_every == 0
        self._i += 1
        wp.launch(drive_kernel, dim=self.n, device=self.dev,
                  inputs=[state.body_q, state.body_qd, model.body_com, self.male, self.tip, self.host, self.sock,
                          self.push, self.spin, self.on, self.k, self.ks, float(t), self.pulse, 1 if update else 0,
                          self.tau, self.depth, self.turns, float(dt), state.body_f])


def place(model, body_world: int, X: wp.transform):
    """Set the free-joint pose of global body `body_world` in model.joint_q (call newton.eval_fk afterwards)."""
    jq = model.joint_q.numpy()
    jqs = model.joint_q_start.numpy()
    jch = model.joint_child.numpy()
    jnt = int(np.flatnonzero(jch == body_world)[0])
    jq[jqs[jnt]:jqs[jnt] + 7] = [*X.p, *X.q]
    model.joint_q.assign(jq)


def tip_pose_for(X_sock_world: wp.transform, tip: wp.transform, depth: float, yaw: float = 0.0) -> wp.transform:
    """Male body pose that puts its tip frame on the socket axis at `depth` (< 0: outside), turned by yaw."""
    X_tip = X_sock_world * wp.transform(wp.vec3(0.0, 0.0, float(depth)), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)))
    return X_tip * wp.transform_inverse(tip)
