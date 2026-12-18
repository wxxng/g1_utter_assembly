"""Throughput sweep: physics steps/s, GPU memory and contact-buffer overflow vs. world count.

Every world screws one leg in with the torque + push controller (as scripts/film_record.py), so the
contact load is the seating load, not an idle scene. Controller every 5 physics steps.
On mjwarp the controller is a Warp kernel and the 5 steps (+ statistics kernels) are one CUDA graph:
no host sync inside the timed loop.

  python -m fad_sim.bench.throughput --backend mjwarp --device cuda:0 --nworld 64,256,1024,4096
  python -m fad_sim.bench.throughput --backend mjwarp --scene assets/scene_g1/scene_g1_convex.xml   # G1 scene
"""
import argparse
import json
import time

import numpy as np

from . import backend as B
from . import scene as S

SUB = 5


def _controller_cpu(be, ids, k, j, push):
    st = S.read(be, ("xmat", "cvel"))
    N = be.nworld; w = np.arange(N)
    z = S.socket_axis(st, ids, k)
    om = st["cvel"][w, ids.leg[j], 0:3]
    tau = S.torque_push_law((om * z).sum(-1))
    xfrc = np.zeros((N, be.m.nbody, 6))
    xfrc[w, ids.leg[j], 0:3] = push * z; xfrc[w, ids.leg[j], 3:6] = tau[:, None] * z
    be.set("xfrc_applied", xfrc)


def run_one(kind, m, N, device=None, warm=20, iters=200, push=2.0, nconmax=1024, njmax=1024):
    ids = S.Ids(m)
    be = B.make(kind, m, N, S.thread_mask(m), device, nconmax=nconmax, njmax=njmax)
    Q, pairs, _ = S.screw_start(m, N)
    k, j = pairs[:, 0], pairs[:, 1]
    be.reset(Q)
    if kind == "mjwarp":
        wp, K = be.wp, be.K
        with wp.ScopedDevice(be.device):
            sock = wp.array(ids.sock[k].astype(np.int32), dtype=int); leg = wp.array(ids.leg[j].astype(np.int32), dtype=int)

        def ctrl():
            with wp.ScopedDevice(be.device):
                wp.launch(K.torque_push, dim=N, inputs=[be.D.xmat, be.D.cvel, sock, leg, float(push)], outputs=[be.D.xfrc_applied])
        sync = wp.synchronize
    else:
        def ctrl():
            _controller_cpu(be, ids, k, j, push)
        sync = lambda: None
    for _ in range(warm):
        ctrl(); be.step(SUB)
    sync(); be.contact_stats(clear=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        ctrl(); be.step(SUB)
    sync(); el = time.perf_counter() - t0
    cs = be.contact_stats(clear=True)
    sps = iters * SUB * N / el
    r = dict(nworld=N, physics_steps_per_s=round(sps), realtime_x=round(sps * be.dt, 1),
             wall_s=round(el, 3), sim_s_per_world=round(iters * SUB * be.dt, 3),
             ncon_max_per_world=int(cs["ncon_max"].max()), overflow_steps=int(cs["overflow_steps"].sum()),
             worlds_with_overflow=int((cs["overflow_steps"] > 0).sum()), **be.memory())
    del be
    return r


def sweep(kind, sizes, device=None, scene=None, iters=200, warm=20, nconmax=1024, njmax=1024, dt=0.001):
    m = S.build(scene=scene, dt=dt)
    rows = []
    for N in sizes:
        r = run_one(kind, m, N, device, warm, iters, nconmax=nconmax, njmax=njmax)
        print(json.dumps(r), flush=True); rows.append(r)
        if kind == "mjwarp":
            try:
                import gc; gc.collect()
            except Exception:
                pass
    return dict(rows=rows, scene=scene or "utter_only_convex", backend=kind, dt=dt, sub_steps=SUB,
                iters=iters, warmup=warm, nconmax=nconmax, njmax=njmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu", choices=["cpu", "mjwarp", "newton"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", default="1,2")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--nconmax", type=int, default=1024)
    ap.add_argument("--njmax", type=int, default=1024)
    a = ap.parse_args()
    print(json.dumps(sweep(a.backend, [int(x) for x in a.nworld.split(",")], a.device, a.scene, a.iters,
                           nconmax=a.nconmax, njmax=a.njmax), indent=1))


if __name__ == "__main__":
    main()
