"""W1 gate runners on Newton (G0-G3 of bench/gates.yaml) and the collision-backend A/B.

  python -m fad_sim.thread.gates g0 --device cuda:0 --nworld 1024
  python -m fad_sim.thread.gates g1 --device cuda:0                 # 144 worlds: 4 sockets x 36 start yaws
  python -m fad_sim.thread.gates g2 --device cuda:0 --nworld 1024
  python -m fad_sim.thread.gates g3 --device cuda:0 --nworld 16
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


def g0(a):
    from .screw import build_batch, run_screw
    n = a.nworld
    b = build_batch([(w % 4, (w + 1) % 4) for w in range(n)], [0.0] * n, device=a.device, backend=a.backend)
    r = run_screw(b, 1.0, on=np.zeros(n), verbose=False)
    import warp as wp
    q = b.state_0.body_q.numpy()
    finite = bool(np.all(np.isfinite(q)))
    return {"G0": dict(steps_without_error=1000 if finite and not r["nan"] else 0)}, dict(steps_per_s=r["steps_per_s"])


def g1(a):
    from .screw import build_batch, run_screw, seated
    cases = list(range(144))
    pairs = [(c % 4, (c % 4 + 1) % 4) for c in cases]
    yaws = [math.radians(10.0 * (c // 4)) for c in cases]
    b = build_batch(pairs, yaws, device=a.device, backend=a.backend)
    r = run_screw(b, a.seconds or 8.0)
    ok = seated(r, b.params)
    fail = [dict(socket=pairs[c][0], leg=pairs[c][1], yaw_deg=10.0 * (c // 4), final_depth_mm=round(1000 * float(r["depth"][-1, c]), 2))
            for c in cases if not ok[c]]
    return {"G1": dict(seated_start_angles=int(ok.sum()))}, dict(cases=len(cases), not_seated=fail, nan=r["nan"],
                                                                 steps_per_s=r["steps_per_s"])


def g2(a, backend=None):
    from .screw import build_batch, run_screw, seated
    n = a.nworld
    b = build_batch([(w % 4, (w + 1) % 4) for w in range(n)], [0.7 * w for w in range(n)], device=a.device,
                    backend=backend or a.backend)
    r = run_screw(b, a.seconds or 6.0)
    ok2 = seated(r, b.params, by_time=2.0)
    okend = seated(r, b.params)
    turns_ok = r["turns"][-1][okend]
    return ({"G2": dict(seated_fraction=float(ok2.mean()))},
            dict(nworld=n, seated_by_2s=int(ok2.sum()), seated_at_end=int(okend.sum()), seconds=a.seconds or 6.0,
                 nan=r["nan"], steps_per_s=r["steps_per_s"], wall_s=r["wall_s"],
                 median_turns_seated=float(np.median(turns_ok)) if len(turns_ok) else None))


def g3(a):
    from .flip import run_flip
    r = run_flip(nworld=a.nworld, device=a.device)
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
    ap.add_argument("gate", choices=["g0", "g1", "g2", "g3", "ab"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "newton", "newton_sdf", "newton_hydro"])
    ap.add_argument("--backends", default="mujoco,newton,newton_sdf,newton_hydro")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    results, extra = dict(g0=g0, g1=g1, g2=g2, g3=g3, ab=ab)[a.gate](a)
    doc = dict(gate=a.gate.upper(), backend=a.backend if a.gate != "ab" else a.backends, results=results, extra=extra,
               meta=meta(a.device), argv=sys.argv[1:])
    if a.gate != "ab":
        from fad_sim.bench.gates import judge, load
        doc["judged"] = {k: v for k, v in judge(load(), results).items() if k in results}
    out = a.out or os.path.join(ROOT, "bench", "results", f"{a.gate}_newton_{a.backend if a.gate != 'ab' else 'ab'}_{datetime.date.today()}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(doc, open(out, "w"), indent=1, default=float)
    print(json.dumps(dict(results=results, judged=doc.get("judged"), out=out), default=float))
