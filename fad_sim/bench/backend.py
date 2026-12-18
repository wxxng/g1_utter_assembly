"""Physics backends behind one small interface, so every bench and gate runs unchanged on
MuJoCo CPU (reference, CI), MuJoCo Warp (GPU, the current g1_utter/ path) and later Newton (W1).

A backend holds `nworld` copies of one compiled MjModel and steps them together. Everything a
bench reads or writes goes through numpy arrays with a leading world axis:

  get(name)  -> (nworld, ...) copy:   qpos, qvel, xpos, xquat, xmat (N, nbody, 9), xipos,
                                      cvel (N, nbody, 6; rot:lin, world frame), site_xpos, time
  set(name, a)                        qpos, qvel, xfrc_applied (N, nbody, 6), mocap_pos, mocap_quat,
                                      eq_active (N, neq)
  set_model(name, a)                  per-world model field, (nworld, ...): geom_friction, geom_solref
  reset(qpos)                         set state, zero velocities/forces/time, forward kinematics
  step(n)                             n physics steps, accumulating contact statistics every step
  contact_stats(clear=True)           per world since the last clear:
                                        min_dist      min signed contact distance, all contacts (m; < 0 is penetration)
                                        min_dist_mask same, contacts that touch a geom in `pen_mask`
                                        ncon_max      most contacts in one step
                                        overflow_steps steps that hit a contact/constraint buffer limit
                                        overflow_bits OR of the backend's overflow flags
  memory()                            device memory in use (GB), when the backend knows it

Contact statistics are taken after every physics step (MJWarp: inside the captured CUDA graph), so
a short spike between control steps is not missed.

A Newton backend (fad_sim/, W1) implements the same methods; see NewtonBackend.
"""
import copy

import mujoco
import numpy as np

STATE_NAMES = ("qpos", "qvel", "xpos", "xquat", "xmat", "xipos", "cvel", "site_xpos", "time")
SET_NAMES = ("qpos", "qvel", "xfrc_applied", "mocap_pos", "mocap_quat", "eq_active")
MODEL_NAMES = ("geom_friction", "geom_solref")


class Backend:
    name = "base"

    def __init__(self, m, nworld, pen_mask=None):
        self.m, self.nworld, self.dt = m, int(nworld), float(m.opt.timestep)
        self.pen_mask = np.zeros(m.ngeom, bool) if pen_mask is None else np.asarray(pen_mask, bool)

    # state
    def reset(self, qpos, qvel=None): raise NotImplementedError
    def get(self, name): raise NotImplementedError
    def set(self, name, value): raise NotImplementedError
    def set_model(self, name, value): raise NotImplementedError
    # stepping and statistics
    def step(self, n=1): raise NotImplementedError
    def contact_stats(self, clear=True): raise NotImplementedError
    def memory(self): return {}
    def info(self): return dict(backend=self.name, nworld=self.nworld, dt=self.dt)


def _empty_stats(n):
    return dict(min_dist=np.full(n, np.inf), min_dist_mask=np.full(n, np.inf), ncon_max=np.zeros(n, int),
                overflow_steps=np.zeros(n, int), overflow_bits=np.zeros(n, int))


class MujocoCpu(Backend):
    """Reference backend: one MjData per world, stepped in a Python loop. Exact MuJoCo, slow."""
    name = "cpu"
    _FULL = (mujoco.mjtWarning.mjWARN_CONTACTFULL, mujoco.mjtWarning.mjWARN_CNSTRFULL)

    def __init__(self, m, nworld=1, pen_mask=None):
        super().__init__(m, nworld, pen_mask)
        self.models = [m] * self.nworld               # replaced per world by set_model
        self.datas = [mujoco.MjData(m) for _ in range(self.nworld)]
        self._mask_idx = None
        self._stats = _empty_stats(self.nworld)

    def reset(self, qpos, qvel=None):
        qpos = np.broadcast_to(np.asarray(qpos, float), (self.nworld, self.m.nq))
        for w, (mw, d) in enumerate(zip(self.models, self.datas)):
            mujoco.mj_resetData(mw, d)
            d.qpos[:] = qpos[w]
            if qvel is not None:
                d.qvel[:] = np.broadcast_to(qvel, (self.nworld, self.m.nv))[w]
            mujoco.mj_forward(mw, d)
        self._stats = _empty_stats(self.nworld)

    def get(self, name):
        if name == "time":
            return np.array([d.time for d in self.datas])
        return np.stack([np.array(getattr(d, name)) for d in self.datas])

    def set(self, name, value):
        assert name in SET_NAMES, name
        value = np.asarray(value)
        for w, d in enumerate(self.datas):
            getattr(d, name)[:] = value[w]

    def set_model(self, name, value):
        assert name in MODEL_NAMES, name
        value = np.asarray(value)
        self.models = [copy.copy(self.m) for _ in range(self.nworld)]
        for w, mw in enumerate(self.models):
            getattr(mw, name)[:] = value[w]

    def step(self, n=1):
        s, mask = self._stats, self.pen_mask
        for w, (mw, d) in enumerate(zip(self.models, self.datas)):
            for _ in range(n):
                full0 = sum(d.warning[i].number for i in self._FULL)
                mujoco.mj_step(mw, d)
                nc = d.ncon
                if nc:
                    dist = d.contact.dist[:nc]
                    s["min_dist"][w] = min(s["min_dist"][w], float(dist.min()))
                    if mask.any():
                        g = d.contact.geom[:nc]
                        sel = mask[g[:, 0]] | mask[g[:, 1]]
                        if sel.any():
                            s["min_dist_mask"][w] = min(s["min_dist_mask"][w], float(dist[sel].min()))
                s["ncon_max"][w] = max(s["ncon_max"][w], nc)
                if sum(d.warning[i].number for i in self._FULL) > full0:
                    s["overflow_steps"][w] += 1; s["overflow_bits"][w] |= 1

    def contact_stats(self, clear=True):
        out = {k: v.copy() for k, v in self._stats.items()}
        if clear:
            self._stats = _empty_stats(self.nworld)
        return out


class MjWarp(Backend):
    """MuJoCo Warp (mujoco_warp). n physics steps + statistics kernels are captured once as a CUDA graph.

    nconmax / njmax are per world (mujoco_warp >= 3.12); the convex threads need nconmax ~ 1024
    (README: at 320 the broadphase overflows and legs pass through the top).
    """
    name = "mjwarp"

    def __init__(self, m, nworld=1, pen_mask=None, device="cuda:0", nconmax=1024, njmax=1024):
        super().__init__(m, nworld, pen_mask)
        import warp as wp
        import mujoco_warp as mjw
        from . import _wp_kernels as K
        self.wp, self.mjw, self.K = wp, mjw, K
        self.device = wp.get_device(device)
        with wp.ScopedDevice(self.device):
            d = mujoco.MjData(m); mujoco.mj_forward(m, d)
            self.M = mjw.put_model(m)
            self.M.opt.warn_overflow = False          # counted per world below instead of printed
            self.D = mjw.put_data(m, d, nworld=self.nworld, nconmax=nconmax, njmax=njmax)
            N = self.nworld
            self._mask = wp.array(self.pen_mask.astype(np.int32), dtype=int)
            self._min_all = wp.full(N, np.inf, dtype=float)
            self._min_mask = wp.full(N, np.inf, dtype=float)
            self._count = wp.zeros(N, dtype=int)
            self._ncon_max = wp.zeros(N, dtype=int)
            self._ovf_steps = wp.zeros(N, dtype=int)
            self._ovf_bits = wp.zeros(N, dtype=int)
        self.nconmax, self.njmax = nconmax, njmax
        self._graphs = {}

    # ---- state
    def reset(self, qpos, qvel=None):
        wp, D = self.wp, self.D
        with wp.ScopedDevice(self.device):
            self.mjw.reset_data(self.M, D)
            D.qpos.assign(np.ascontiguousarray(np.broadcast_to(np.asarray(qpos, np.float32), (self.nworld, self.m.nq))))
            if qvel is not None:
                D.qvel.assign(np.ascontiguousarray(np.broadcast_to(np.asarray(qvel, np.float32), (self.nworld, self.m.nv))))
            self.mjw.forward(self.M, D)
            self.contact_stats(clear=True)
            D.overflow.zero_()

    def get(self, name):
        a = getattr(self.D, name).numpy()
        if name == "xmat":
            a = a.reshape(self.nworld, -1, 9)
        return a.astype(np.float64) if a.dtype == np.float32 else a

    def set(self, name, value):
        assert name in SET_NAMES, name
        arr = getattr(self.D, name)
        v = np.asarray(value)
        v = v.astype(bool) if name == "eq_active" else v.astype(np.float32)
        arr.assign(np.ascontiguousarray(v.reshape(arr.numpy().shape)))

    def set_model(self, name, value):
        assert name in MODEL_NAMES, name
        wp = self.wp
        old = getattr(self.M, name)
        v = np.ascontiguousarray(np.asarray(value, np.float32))
        with wp.ScopedDevice(self.device):
            setattr(self.M, name, wp.array(v, dtype=old.dtype))
        self._graphs.clear()                            # graphs captured the old array

    # ---- stepping
    def _launch_n(self, n):
        wp, K, D = self.wp, self.K, self.D
        for _ in range(n):
            self.mjw.step(self.M, D)
            wp.launch(K.contact_reduce, dim=D.naconmax,
                      inputs=[D.nacon, D.contact.dist, D.contact.worldid, D.contact.geom, self._mask],
                      outputs=[self._min_all, self._min_mask, self._count])
            wp.launch(K.world_reduce, dim=self.nworld,
                      inputs=[D.overflow, self._count, self._ncon_max, self._ovf_steps, self._ovf_bits])

    def step(self, n=1):
        wp = self.wp
        with wp.ScopedDevice(self.device):
            if not self.device.is_cuda:
                return self._launch_n(n)
            if n not in self._graphs:
                self._launch_n(1)                      # compile kernels outside the capture
                with wp.ScopedCapture() as cap:
                    self._launch_n(n)
                self._graphs[n] = cap.graph
            wp.capture_launch(self._graphs[n])

    def contact_stats(self, clear=True):
        out = dict(min_dist=self._min_all.numpy().astype(float), min_dist_mask=self._min_mask.numpy().astype(float),
                   ncon_max=self._ncon_max.numpy().astype(int), overflow_steps=self._ovf_steps.numpy().astype(int),
                   overflow_bits=self._ovf_bits.numpy().astype(int))
        if clear:
            self._min_all.fill_(np.inf); self._min_mask.fill_(np.inf)
            for a in (self._ncon_max, self._ovf_steps, self._ovf_bits, self._count):
                a.zero_()
        return out

    def memory(self):
        dev = self.device
        if not dev.is_cuda:
            return {}
        return dict(gpu_name=dev.name, gpu_total_gb=round(dev.total_memory / 2**30, 2),
                    gpu_used_gb=round((dev.total_memory - dev.free_memory) / 2**30, 2))   # whole device, all processes

    def info(self):
        return dict(super().info(), device=str(self.device), nconmax=self.nconmax, njmax=self.njmax)


class NewtonBackend(Backend):
    """Placeholder for the Newton / Isaac Lab 3 backend (W1, fad_sim/assets + fad_sim/thread).

    To plug in: build the same scene with Newton's ModelBuilder (MuJoCo Warp solver), keep MuJoCo body,
    site and geom indices or provide a name -> index map, and implement the methods of Backend with
    the same array shapes. Penetration: Newton's contact distance (negative = penetration).
    """
    name = "newton"

    def __init__(self, *a, **k):
        raise NotImplementedError("Newton backend is not ported yet (W1). Use --backend cpu or mjwarp.")


def make(kind, m, nworld=1, pen_mask=None, device=None, nconmax=1024, njmax=1024):
    if kind == "cpu":
        return MujocoCpu(m, nworld, pen_mask)
    if kind == "mjwarp":
        return MjWarp(m, nworld, pen_mask, device=device or "cuda:0", nconmax=nconmax, njmax=njmax)
    if kind == "newton":
        return NewtonBackend(m, nworld)
    raise ValueError(kind)


def quat_mul(a, b):
    """Hamilton product of (..., 4) wxyz quaternions."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_angle(a, b):
    """Rotation angle (rad) between (..., 4) unit quaternions."""
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


def yaw_quat(yaw):
    yaw = np.asarray(yaw, float)
    return np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)


__all__ = ["Backend", "MujocoCpu", "MjWarp", "NewtonBackend", "make", "quat_mul", "quat_angle", "yaw_quat"]
