"""W1 gate runners on Newton (G0-G4 of bench/gates.yaml) and the collision-backend A/B.

  python -m fad_sim.thread.gates g0 --device cuda:0 --nworld 1024
  python -m fad_sim.thread.gates g1 --device cuda:0                 # 4 sockets x 36 yaws x 4 offsets, hand drive
  python -m fad_sim.thread.gates g1ab --device cuda:0 --backends mujoco,newton_sdf,newton_hydro
  python -m fad_sim.thread.gates g1 --device cuda:0 --backend helical      # lip + phase gate + screw joint
  python -m fad_sim.thread.gates g2 --device cuda:0 --nworld 1024
  python -m fad_sim.thread.gates g3 --device cuda:0 --nworld 16
  python -m fad_sim.thread.gates g4 --device cuda:0 --nworld 1024   # penetration; --push N for a harder push
  python -m fad_sim.thread.gates ab --device cuda:0 --nworld 256    # G2 on every collision backend
Each writes bench/results/<gate>_newton_<date>.json (or --out) with the metrics named in gates.yaml under
"results" (the format of `python -m fad_sim.bench.gates --judge`), plus versions, device and git commit.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def meta(device):
    import mujoco
    import warp as wp

    import newton
    try:
        import mujoco_warp
        mjw = getattr(mujoco_warp, "__version__", "?")
    except ImportError:
        mjw = None
    try:
        commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--", "fad_sim", "assets"], text=True).strip())
    except Exception:
        commit, dirty = None, None
    dev = wp.get_device(device)
    return dict(date=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), commit=commit, dirty=dirty,
                device=str(dev), device_name=getattr(dev, "name", str(dev)), newton=newton.__version__, warp=wp.config.version,
                mujoco=mujoco.__version__, mujoco_warp=mjw, slurm_job=os.environ.get("SLURM_JOB_ID"))


def product(a):
    from ..assets.utter import load_product
    return load_product(a.product) if a.product != "utter" else None


def g0(a):
    from .screw import build_batch, run_screw
    n = a.nworld
    b = build_batch([(w % 4, (w + 1) % 4) for w in range(n)], [0.0] * n, device=a.device, backend=a.backend)
    r = run_screw(b, 1.0, on=np.zeros(n), verbose=False)
    import warp as wp
    q = b.state_0.body_q.numpy()
    finite = bool(np.all(np.isfinite(q)))
    return {"G0": dict(steps_without_error=1000 if finite and not r["nan"] else 0)}, dict(steps_per_s=r["steps_per_s"])


def g1(a, backend=None):
    """G1: 4 sockets x 36 start yaws (10 deg apart) x start-yaw offsets, hand drive by default.

    Batched per socket (leg (k + 1) % 4 into socket k), threads on that pair only (--used-only, default on), in
    batches of --max-worlds (default all 36 x offsets; newton_hydro needs 36 on a 24 GB GPU: 18.6 GB peak).
    Returns seated counts per offset and per socket, speed (physics steps/s over all worlds) and memory."""
    import warp as wp

    from .screw import build_batch, leg_yaw_deg, run_screw, seated
    be = backend or a.backend
    offs = [float(x) for x in a.offsets.split(",")]
    dev = wp.get_device(a.device)
    mem = dev.is_cuda and wp.is_mempool_enabled(dev)
    seconds = a.seconds or 10.0
    cases, fail, sps, walls, peak = [], [], [], [], 0
    all_yaws = [10.0 * i + o for o in offs for i in range(36)]
    chunk = a.max_worlds or len(all_yaws)
    nan_worlds = 0
    for k in range(4):
        for c0 in range(0, len(all_yaws), chunk):
            yaws_deg = all_yaws[c0:c0 + chunk]
            t0 = time.time()
            b = build_batch([(k, (k + 1) % 4)] * len(yaws_deg), [math.radians(y) for y in yaws_deg], device=a.device,
                            backend=be, used_only=a.used_only, kh=a.kh or None, dt=a.dt, phase_gate=a.phase_gate)
            build_s = time.time() - t0
            r = run_screw(b, seconds, ctrl=a.ctrl, verbose=False)
            ok = seated(r, b.params)
            yaw_end = leg_yaw_deg(b)
            n_catch = b.coupling.n_catch.numpy() if b.coupling is not None else None
            if mem:
                peak = max(peak, wp.get_mempool_used_mem_high(dev))
            nan_worlds += int((~np.isfinite(r["depth"]).all(axis=0)).sum())
            sps.append(r["steps_per_s"]); walls.append(dict(build_s=round(build_s, 1), run_s=round(r["wall_s"], 1)))
            for w, y in enumerate(yaws_deg):
                cases.append(dict(socket=k, leg=(k + 1) % 4, yaw_deg=y, offset_deg=offs[(c0 + w) // 36], seated=bool(ok[w]),
                                  final_depth_mm=round(1000 * float(r["depth"][-1, w]), 2),
                                  final_yaw_deg=round(float(yaw_end[w]), 1),
                                  **({} if n_catch is None else dict(n_catch=int(n_catch[w])))))
            fail += [c for c in cases[-len(yaws_deg):] if not c["seated"]]
            print(f"{be} socket {k} worlds {c0}..{c0 + len(yaws_deg) - 1}: seated {int(ok.sum())}/{len(ok)}  "
                  f"{r['steps_per_s']:.0f} steps/s  nan {r['nan']}", flush=True)
            del b
    per_off = {str(o): sum(c["seated"] for c in cases if c["offset_deg"] == o) for o in offs}
    n_ok = sum(c["seated"] for c in cases)
    yaw_seated = [c["final_yaw_deg"] for c in cases if c["seated"]]
    res = {"G1": dict(seated_fraction=n_ok / len(cases), seated_min_offset=min(per_off.values()))}
    return res, dict(backend=be, ctrl=a.ctrl, used_only=a.used_only, offsets_deg=offs, seconds=seconds, cases=len(cases),
                     seated=n_ok, seated_per_offset=per_off,
                     seated_per_socket={str(k): sum(c["seated"] for c in cases if c["socket"] == k) for k in range(4)},
                     not_seated=fail, nan_worlds=nan_worlds, worlds_per_batch=chunk, steps_per_s_per_batch=[round(x) for x in sps],
                     steps_per_s=float(np.mean(sps)), mempool_peak_gb=round(peak / 2**30, 3) if mem else None,
                     wall=walls, kh=a.kh or None, dt=a.dt, phase_gate=a.phase_gate,
                     seated_yaw_deg=_circ_stats(yaw_seated))


def _circ_stats(deg):
    """Circular mean and spread [deg] of seated yaws (None when empty)."""
    if not deg:
        return None
    z = np.exp(1j * np.radians(deg))
    m = z.mean()
    err = np.degrees(np.angle(z / m))
    return dict(mean=round(float(np.degrees(np.angle(m))), 1), p05=round(float(np.percentile(err, 5)), 1),
                p95=round(float(np.percentile(err, 95)), 1), max_abs=round(float(np.abs(err).max()), 1))


def g1ab(a):
    """G1 on each collision backend (convex pieces on MJWarp, Newton SDF point contacts, SDF hydroelastic)."""
    out, extra = {}, {}
    for be in a.backends.split(","):
        try:
            res, ex = g1(a, backend=be)
            out[be] = res["G1"]; extra[be] = ex
        except Exception as e:                              # a backend that does not build is a result too
            import traceback
            out[be] = None; extra[be] = dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        print(be, out[be], {k: v for k, v in extra[be].items() if k in ("seated", "steps_per_s", "mempool_peak_gb", "error")},
              flush=True)
    return {"G1AB": out}, extra


def g2(a, backend=None):
    from .screw import build_batch, run_screw, seated
    n = a.nworld
    b = build_batch([(w % 4, (w + 1) % 4) for w in range(n)], [0.7 * w for w in range(n)], device=a.device,
                    backend=backend or a.backend, params=product(a))
    hand = a.ctrl == "hand"                                 # 1 rev/s: 4.4 turns take 5-7 s; the free spin takes 1-2 s
    seconds, by = a.seconds or (10.0 if hand else 6.0), 8.0 if hand else 2.0
    r = run_screw(b, seconds, ctrl=a.ctrl)
    okby = seated(r, b.params, by_time=by)
    okend = seated(r, b.params)
    turns_ok = r["turns"][-1][okend]
    return ({"G2": dict(seated_fraction=float(okby.mean()))},
            dict(nworld=n, ctrl=a.ctrl, by_time_s=by, seated_by_time=int(okby.sum()), seated_at_end=int(okend.sum()), seconds=seconds,
                 nan=r["nan"], steps_per_s=r["steps_per_s"], wall_s=r["wall_s"],
                 median_turns_seated=float(np.median(turns_ok)) if len(turns_ok) else None))


def g4(a, backend=None):
    """G4: deepest thread penetration after every physics step while a leg is screwed in, as G2 but with the push as a
    parameter. A run that dropped contacts does not count (overflow_worlds, newton_buffers)."""
    from .penetration import PenetrationMeter, dropped_contacts, summary
    from .screw import build_batch, run_screw, seated
    n, be, hand = a.nworld, backend or a.backend, a.ctrl == "hand"
    b = build_batch([(w % 4, (w + 1) % 4) for w in range(n)], [0.7 * w for w in range(n)], device=a.device, backend=be)
    seconds = a.seconds or (10.0 if hand else 2.0)
    meter = PenetrationMeter(b.solver, n, b.pipeline, b.contacts)
    r = run_screw(b, seconds, ctrl=a.ctrl, push=a.push, meter=meter)
    ok = np.isfinite(r["depth"]).all(0)
    s = summary(r["pen"], ok)
    if a.npz:
        np.savez_compressed(a.npz, t=r["t"], depth=r["depth"], turns=r["turns"], pen=r["pen"])
    return ({"G4": dict(max_penetration_mm=s["thread"]["max_mm"])},
            dict(nworld=n, ctrl=a.ctrl, push_N=a.push, seconds=seconds, penetration=s, nan_worlds=int((~ok).sum()),
                 overflow_worlds=int(dropped_contacts(b.solver).sum()), newton_buffers=meter.newton_buffers(),
                 seated_at_end=int(seated(r, b.params).sum()),
                 max_depth_mm=float(1000 * r["depth"][:, ok].max()), wall_s=r["wall_s"]))


def g3(a):
    from .flip import run_flip
    r = run_flip(nworld=a.nworld, device=a.device, params=product(a), load=a.load)
    return {"G3": dict(max_depth_loss_mm=r["max_depth_loss_mm"], max_unscrew_deg=r["max_unscrew_deg"])}, r


def ab(a):
    out, extra = {}, {}
    for be in a.backends.split(","):
        try:
            res, ex = g2(a, backend=be)
            out[be] = res["G2"]; extra[be] = ex
        except Exception as e:                              # a backend that does not build is a result too
            out[be] = None; extra[be] = dict(error=f"{type(e).__name__}: {e}")
        print(be, out[be], {k: v for k, v in extra[be].items() if k in ("steps_per_s", "nan", "error")}, flush=True)
    return {"AB": out}, extra


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=["g0", "g1", "g2", "g3", "g4", "ab", "g1ab"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "newton", "newton_sdf", "newton_hydro", "helical"])
    ap.add_argument("--backends", default="mujoco,newton,newton_sdf,newton_hydro")
    ap.add_argument("--ctrl", default="hand", choices=["hand", "torque"], help="G1 / G2 drive (screw.HAND or the README torque)")
    ap.add_argument("--offsets", default="0,2.5,5,7.5", help="G1 start-yaw offsets [deg]; 144 cases each")
    ap.add_argument("--used-only", default=True, action=argparse.BooleanOptionalAction,
                    help="G1: thread only the screwed pair in each world")
    ap.add_argument("--max-worlds", type=int, default=0, help="G1: worlds per batch (default 36 x offsets)")
    ap.add_argument("--kh", type=float, default=0.0, help="hydroelastic stiffness (default sdf_mesh.HYDRO_KH)")
    ap.add_argument("--push", type=float, default=2.0, help="G4: axial push on the leg [N]")
    ap.add_argument("--product", default="utter", choices=["utter", "utter_stool"], help="G2 / G3: which UTTER product")
    ap.add_argument("--load", type=float, default=0.0, help="G3: weight on the standing piece for its last second [N]")
    ap.add_argument("--npz", default="", help="G4: save depth, turns and penetration over time")
    ap.add_argument("--dt", type=float, default=0.001, help="physics time step [s] (convex threads need 1 ms)")
    ap.add_argument("--phase-gate", default=True, action=argparse.BooleanOptionalAction,
                    help="helical: catch only within the thread-phase window (fad_sim.thread.helical.CATCH)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    multi = a.gate in ("ab", "g1ab")
    results, extra = dict(g0=g0, g1=g1, g2=g2, g3=g3, g4=g4, ab=ab, g1ab=g1ab)[a.gate](a)
    doc = dict(gate=a.gate.upper(), backend=a.backend if not multi else a.backends, results=results, extra=extra,
               meta=meta(a.device), argv=sys.argv[1:])
    if not multi:
        from fad_sim.bench.gates import judge, load
        doc["judged"] = {k: v for k, v in judge(load(), results).items() if k in results}
    out = a.out or os.path.join(ROOT, "bench", "results", f"{a.gate}_newton_{a.backend if not multi else a.gate}_{datetime.date.today()}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(doc, open(out, "w"), indent=1, default=float)
    print(json.dumps(dict(results=results, judged=doc.get("judged"), out=out), default=float))
