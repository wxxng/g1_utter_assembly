"""Spin test: a constant torque about the socket axis screws a leg in; how far does it go per turn?

Matches the "spin test" row of the real2sim table in the plan: the same constant torques can be applied to a
real UTTER leg and the advance per turn compared. Per world: one leg at the mouth of one socket at a start
yaw is first started by hand, i.e. with the torque + push law of tests/test_convex_thread.py until the tip is
ENGAGE_MM deep (a real spin test also starts with the thread caught). From then on only a constant torque
about the socket axis and a constant axial push (default 0: gravity only; the top lies upside down and the
leg hangs above the socket). All numbers below are taken after the switch.

The torque is that of a torque-limited driver: `tau` while the leg turns slower than TARGET_TPS, backed off
above it (same law and gain as the test, tau0 = limit = tau). A bare constant torque on a leg with ~2e-5
kg m^2 about its axis and almost no thread friction spins it up to hundreds of turns/s and throws it out;
a real driver or hand does not do that either. A stall (friction > tau) shows up as "jammed".

Grid axes (every combination is one cell, every cell runs the start yaws as worlds):
  torque        N m       default 0.05, 0.1, 0.2
  friction      -         sliding friction of the thread pieces (g1_utter default 0.3)
  solref        s         time constant of the thread contacts (default 0.0015)
  clearance     m         radial clearance crest-to-root (g1_utter default 0.0003); rebuilds the model

Per cell: advance per turn / pitch over the engaged stretch (3 mm .. seat - 4 mm), turns/s while engaged,
time to seat, and fractions seated / jammed (turning < 0.05 turn in the last 0.5 s, not seated) / NaN.

  python -m fad_sim.bench.spin --backend cpu --torque 0.1 --yaws 2 --seconds 3
  python -m fad_sim.bench.spin --backend mjwarp --device cuda:0 --torque 0.05,0.1,0.2 \
      --friction 0.2,0.3,0.5 --solref 0.0015,0.004 --clearance 0,0.0002,0.0004 --yaws 16 --seconds 8
"""
import argparse
import itertools
import json
import math

import numpy as np

from . import backend as B
from . import scene as S


ENGAGE_MM = 3.0
TARGET_TPS = 1.0               # driver speed limit, turns/s (the test controller's target)


def _fit_rate(turns, dep):
    sel = np.isfinite(dep) & (dep > 0.003) & (dep < S.SEAT - 0.004)
    if sel.sum() < 4 or np.ptp(turns[sel]) < 0.25:
        return float("nan"), float("nan")
    rate = np.polyfit(turns[sel], dep[sel], 1)[0]
    return float(rate), float(sel.sum())


def run_cell_batch(kind, m, cells, yaws, seconds, push, device=None, decim=5, nconmax=1024, njmax=1024):
    """All cells that share one compiled model (same clearance) run as one batch of len(cells) * len(yaws) worlds.
    cells: list of dict(torque, friction, solref)."""
    ids = S.Ids(m)
    nc, ny = len(cells), len(yaws)
    N = nc * ny
    be = B.make(kind, m, N, S.thread_mask(m), device, nconmax=nconmax, njmax=njmax)
    ridge = S.ridge_geoms(m)
    fr = np.repeat(m.geom_friction[None], N, 0); sr = np.repeat(m.geom_solref[None], N, 0)
    tau = np.zeros(N)
    for c, cell in enumerate(cells):
        sl = slice(c * ny, (c + 1) * ny)
        fr[sl, ridge, 0] = cell["friction"]; sr[sl, ridge, 0] = cell["solref"]; tau[sl] = cell["torque"]
    be.set_model("geom_friction", fr); be.set_model("geom_solref", sr)
    pairs = [(0, 0)] * N
    Q, pairs, _ = S.screw_start(m, N, pairs, np.tile(yaws, nc))
    k, j = pairs[:, 0], pairs[:, 1]
    be.reset(Q)
    w = np.arange(N); xfrc = np.zeros((N, m.nbody, 6))
    ang = np.zeros(N); hist_t, hist_turn, hist_dep, hist_on = [], [], [], []
    on = np.zeros(N, bool); t_on = np.full(N, np.nan)
    st = S.read(be)
    for i in range(int(round(seconds / be.dt / decim))):
        z = S.socket_axis(st, ids, k)
        dep_now = S.depth(st, ids, k, j)
        newly = ~on & (dep_now > ENGAGE_MM / 1000)
        t_on[newly] = i * decim * be.dt; on |= newly
        start_tau = S.torque_push_law(S.rel_spin(st, ids, k, j))
        xfrc[w, ids.leg[j], 0:3] = np.where(on, push, 2.0)[:, None] * z
        spin = S.rel_spin(st, ids, k, j)
        drive = S.torque_push_law(spin, tau0=tau, target=2 * math.pi * TARGET_TPS, limit=tau)
        xfrc[w, ids.leg[j], 3:6] = np.where(on, drive, start_tau)[:, None] * z
        be.set("xfrc_applied", xfrc)
        be.step(decim)
        st = S.read(be)
        ang += np.where(on, S.rel_spin(st, ids, k, j), 0.0) * be.dt * decim
        hist_t.append((i + 1) * decim * be.dt); hist_turn.append(ang / (2 * math.pi)); hist_dep.append(S.depth(st, ids, k, j))
        hist_on.append(on.copy())
    t, turns, dep, ON = np.array(hist_t), np.array(hist_turn), np.array(hist_dep), np.array(hist_on)    # (T,), (T, N)
    dep = np.where(ON, dep, np.nan)                 # only the constant-torque stretch counts
    seated_t = np.full(N, np.nan)
    for n in range(N):
        hit = np.nonzero(dep[:, n] > S.SEAT - S.SEATED_TOL)[0]
        if len(hit):
            seated_t[n] = t[hit[0]] - t_on[n]
    nan = ~np.isfinite(np.where(ON, np.array(hist_dep), 0.0)).all(0) | ~on
    last = t > t[-1] - 0.5
    still = np.abs(turns[last][-1] - turns[last][0]) < 0.05 if last.sum() > 1 else np.zeros(N, bool)
    seated = np.nan_to_num(dep[-1], nan=-1.0) > S.SEAT - S.SEATED_TOL
    out = []
    for c, cell in enumerate(cells):
        sl = slice(c * ny, (c + 1) * ny)
        rates, tps = [], []
        for n in range(sl.start, sl.stop):
            if nan[n]:
                continue
            r, _ = _fit_rate(turns[:, n], dep[:, n])
            rates.append(r)
            eng = np.nan_to_num((dep[:, n] > 0.003) & (dep[:, n] < S.SEAT - 0.004)).astype(bool)
            if eng.sum() > 2:
                te = t[eng]; tu = turns[eng, n]
                tps.append((tu[-1] - tu[0]) / max(te[-1] - te[0], 1e-9))
        rates = np.array(rates, float)
        out.append(dict(cell, n=ny,
                        advance_per_turn_over_pitch=float(np.nanmedian(rates) / S.PITCH) if np.isfinite(rates).any() else float("nan"),
                        advance_per_turn_over_pitch_min=float(np.nanmin(rates) / S.PITCH) if np.isfinite(rates).any() else float("nan"),
                        turns_per_s_engaged=float(np.median(tps)) if tps else float("nan"),
                        seat_time_s_median=float(np.nanmedian(seated_t[sl])) if np.isfinite(seated_t[sl]).any() else float("nan"),
                        seated_fraction=float(seated[sl].mean()), jammed_fraction=float((still[sl] & ~seated[sl] & ~nan[sl]).mean()),
                        nan_or_never_engaged_fraction=float(nan[sl].mean()),
                        final_depth_mm_median=float(np.nanmedian(1000 * dep[-1, sl]))))
    return out


def grid(kind, torques, frictions, solrefs, clearances, nyaw=4, seconds=6.0, push=0.0, device=None, nconmax=1024, njmax=1024):
    yaws = np.linspace(0, 2 * math.pi, nyaw, endpoint=False)
    rows = []
    for cl in clearances:
        m = S.build(radial_clear=cl)
        cells = [dict(torque=t, friction=f, solref=s, clearance=cl) for t, f, s in itertools.product(torques, frictions, solrefs)]
        for r in run_cell_batch(kind, m, [{k: v for k, v in c.items() if k != "clearance"} for c in cells], yaws, seconds, push,
                                device, nconmax=nconmax, njmax=njmax):
            r["clearance"] = cl
            print(json.dumps(r), flush=True); rows.append(r)
    return dict(rows=rows, backend=kind, yaws=nyaw, seconds=seconds, push_N=push, target_turns_per_s=TARGET_TPS,
                engage_mm=ENGAGE_MM, pitch_mm=1000 * S.PITCH, seat_mm=1000 * S.SEAT)


def _floats(s):
    return [float(x) for x in s.split(",") if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu", choices=["cpu", "mjwarp", "newton"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--torque", default="0.05,0.1,0.2")
    ap.add_argument("--friction", default="0.3")
    ap.add_argument("--solref", default="0.0015")
    ap.add_argument("--clearance", default="0.0003")
    ap.add_argument("--yaws", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--push", type=float, default=0.0)
    a = ap.parse_args()
    r = grid(a.backend, _floats(a.torque), _floats(a.friction), _floats(a.solref), _floats(a.clearance), a.yaws, a.seconds, a.push, a.device)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
