"""Fit the simulated UTTER thread to one measurement session (grid search, MuJoCo CPU).

  python -m real2sim.fit real2sim/data/2027-01-10 [--grid real2sim/grid.json] [--out real2sim/out/<session>]
                        [--jobs 8] [--refine] [--round 1]

Steps (the FUSE loop: same start condition in sim and real, compare per condition):
  1. calipers + scale -> geometry and mass (schema.dims_to_params); these are not searched
  2. every run in runs.csv names a condition (start angle, axial load, speed or torque); the
     sim bench (rig.py) replays each distinct condition once per grid point
  3. loss per run, averaged over runs:
       torque_angle  curve RMSE / median real running torque  (torque vs angle before seat)
                     + |turns-to-seat error| / 0.25 turn  + 1 if one seated and the other did not
       spin          turns(t) RMSE / 0.5 turn + |seat time error| / 0.5 s + seated mismatch
     plus a prior pulling radial_clear toward the caliper value (bore_d - thread_minor_d) / 2
     (0.1 per sigma^2, capped at 3 sigma)
  4. best grid point -> candidate utter_params.json + thread_convex kwargs + helical frictionloss
  5. near-optimal set (loss <= best x (1 + tol)) -> per-parameter spread u; randomization range
     = best +- range_factor x u (2 x the error left after the fit), clipped at 0
Outputs in --out: fit.json, candidate_params.json, randomization.json, pairs.csv, report.md,
and one line appended to real2sim/rounds.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import itertools
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from real2sim import features as F
from real2sim import rig as R
from real2sim import schema

HERE = os.path.dirname(os.path.abspath(__file__))
FIT_KEYS = list(R.FIT_DEFAULTS)


# ----------------------------------------------------------------------------- sim side

def _sim_condition(rig_cache, geom, theta, cond):
    kind = cond[0]
    if kind == "torque_angle":
        _, start, load, speed, stop = cond
        key = 0.0
    else:
        _, start, load, torque, inertia = cond
        key = inertia
    if key not in rig_cache:
        rig_cache[key] = R.build({**geom, **theta}, extra_inertia=key)
    rig = rig_cache[key]
    if kind == "torque_angle":
        r = R.torque_angle(rig, start_deg=start, axial_load=load, speed_rps=speed, torque_stop=stop)
    else:
        r = R.spin(rig, start_deg=start, axial_load=load, torque=torque)
    return dict(t=r.t, angle=r.angle, torque=r.torque, depth=r.depth, seated=r.seated, max_pen=r.max_pen)


def simulate_point(args):
    """All conditions at one grid point. Returns {cond: sim record} or {'error': msg}."""
    geom, theta, conds, cache_dir = args
    key = hashlib.sha1(json.dumps([geom, theta, conds], sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, key + ".pkl") if cache_dir else None
    if path and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    try:
        rigs = {}
        out = {c: _sim_condition(rigs, geom, theta, c) for c in conds}
    except Exception as e:          # e.g. no click found: this geometry does not engage
        out = {"error": repr(e)}
    if path:
        pickle.dump(out, open(path, "wb"))
    return out


# ----------------------------------------------------------------------------- loss

def run_features(run_kind, t, angle, torque, travel_turns, torque_stop=math.inf):
    if run_kind == "torque_angle":
        return F.torque_angle_features(angle, torque, travel_turns, torque_stop)
    return F.spin_features(t, angle)


def pair_terms(run: schema.Run, real_f, sim_f, tau_ref, cfg):
    """Loss terms of one real run against its paired sim run (unweighted, already scaled)."""
    sc = cfg["scales"]
    terms = {}
    if run.kind == "torque_angle":
        terms["seated"] = float(real_f.seated != sim_f.seated)
        if real_f.seated and sim_f.seated:
            rm = F.curve_rmse(real_f, sim_f)
            terms["curve"] = (rm if np.isfinite(rm) else 1.0 * tau_ref) / tau_ref
            terms["turns"] = abs(real_f.turns_to_seat - sim_f.turns_to_seat) / sc["turns"]
        else:
            terms["curve"] = abs(real_f.running - sim_f.running) / tau_ref if np.isfinite(real_f.running * sim_f.running) else 1.0
            terms["turns"] = 1.0
    else:
        terms["seated"] = float(real_f.seated != sim_f.seated)
        terms["spin"] = F.spin_rmse(real_f, sim_f) / sc["spin_turns"]
        if real_f.seated and sim_f.seated:
            terms["spin_seat_time"] = abs(real_f.seat_time - sim_f.seat_time) / sc["spin_seat_time_s"]
    return terms


def score(runs, real_feats, sims, theta, geom, cfg, prior, tau_ref):
    if "error" in sims:
        return math.inf, {}, []
    w = cfg["weights"]
    travel_turns = geom.get("travel", R.base_params()["travel"]) / geom.get("pitch", R.base_params()["pitch"])
    total, rows = 0.0, []
    acc = {}
    for run, rf in zip(runs, real_feats):
        s = sims[run.condition()]
        sf = run_features(run.kind, s["t"], s["angle"], s["torque"], travel_turns, run.torque_stop)
        terms = pair_terms(run, rf, sf, tau_ref, cfg)
        loss = sum(w[k] * v for k, v in terms.items())
        total += loss
        for k, v in terms.items():
            acc.setdefault(k, []).append(v)
        rows.append((run, rf, sf, s, terms, loss))
    total /= max(1, len(runs))
    if "radial_clear" in prior:
        c, sd = prior["radial_clear"]
        sd = max(sd, cfg["scales"]["clear_prior_floor_m"])
        # 0.1 per sigma^2, capped at 3 sigma: the calipers break ties, the runs decide
        total += w["clear_prior"] * 0.1 * min(((theta["radial_clear"] - c) / sd) ** 2, 9.0)
    return total, {k: float(np.mean(v)) for k, v in acc.items()}, rows


# ----------------------------------------------------------------------------- main

def load_grid(path):
    cfg = json.load(open(path))
    grid = {k: cfg[k] for k in FIT_KEYS if k in cfg}
    for k in FIT_KEYS:
        grid.setdefault(k, [R.FIT_DEFAULTS[k]])
    return cfg, grid


def run_grid(points, geom, conds, jobs, cache_dir):
    args = [(geom, th, conds, cache_dir) for th in points]
    if jobs <= 1:
        return [simulate_point(a) for a in args]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(simulate_point, args, chunksize=1))


def fit(session_dir, grid_path=None, out_dir=None, jobs=None, refine=False, round_id=None, rounds_csv=None,
        verbose=True):
    grid_path = grid_path or os.path.join(HERE, "grid.json")
    out_dir = out_dir or os.path.join(HERE, "out", os.path.basename(os.path.normpath(session_dir)))
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, "cache"); os.makedirs(cache_dir, exist_ok=True)
    jobs = jobs or max(1, (os.cpu_count() or 2) - 0)
    cfg, grid = load_grid(grid_path)
    meta, dims, runs = schema.load_session(session_dir)
    current = R.base_params()
    stats = schema.dimension_stats(dims) if dims else {}
    geom, prior = schema.dims_to_params(stats, current) if stats else ({}, {})
    p_geom = {**current, **geom}
    travel_turns = p_geom["travel"] / p_geom["pitch"]
    real_feats = [run_features(r.kind, r.t, r.angle, r.torque, travel_turns, r.torque_stop) for r in runs]
    ta_running = [f.running for r, f in zip(runs, real_feats) if r.kind == "torque_angle" and np.isfinite(f.running)]
    tau_ref = max(float(np.median(ta_running)) if ta_running else 0.02, 0.005)
    conds = sorted({r.condition() for r in runs}, key=str)

    points = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    if verbose:
        print(f"{len(runs)} runs, {len(conds)} sim conditions, {len(points)} grid points, {jobs} jobs", flush=True)
    sims = run_grid(points, geom, conds, jobs, cache_dir)
    results = []
    for th, s in zip(points, sims):
        L, parts, _ = score(runs, real_feats, s, th, geom, cfg, prior, tau_ref)
        results.append(dict(theta=th, loss=L, parts=parts))
    if refine:   # one round of half steps around the best point, per parameter
        best = min(results, key=lambda r: r["loss"])["theta"]
        extra = []
        for k, vals in grid.items():
            if len(vals) < 2:
                continue
            step = min(abs(b - a) for a, b in zip(vals, vals[1:])) / 2
            for v in (best[k] - step, best[k] + step):
                if min(vals) <= v <= max(vals):
                    extra.append({**best, k: v})
        sims2 = run_grid(extra, geom, conds, jobs, cache_dir)
        for th, s in zip(extra, sims2):
            L, parts, _ = score(runs, real_feats, s, th, geom, cfg, prior, tau_ref)
            results.append(dict(theta=th, loss=L, parts=parts))
        points += extra; sims += sims2

    i_best = int(np.argmin([r["loss"] for r in results]))
    best = results[i_best]
    best_sims = sims[i_best]
    L, parts, rows = score(runs, real_feats, best_sims, best["theta"], geom, cfg, prior, tau_ref)

    # randomization: 2 x the spread of the near-optimal set
    tol = cfg.get("near_optimal_tol", 0.1)
    near = [r for r in results if np.isfinite(r["loss"]) and r["loss"] <= best["loss"] * (1 + tol) + 1e-12]
    rand = {}
    for k, vals in grid.items():
        steps = [abs(b - a) for a, b in zip(sorted(vals), sorted(vals)[1:])]
        floor = min(steps) / 2 if steps else 0.0
        u = max([abs(r["theta"][k] - best["theta"][k]) for r in near] + [floor])
        lo, hi = best["theta"][k] - cfg.get("range_factor", 2.0) * u, best["theta"][k] + cfg.get("range_factor", 2.0) * u
        # not clipped to the grid: a range past the grid edge says the grid should grow
        rand[k] = dict(best=best["theta"][k], spread=u, low=max(lo, 0.0), high=hi, n_near_optimal=len(near),
                       at_grid_edge=best["theta"][k] in (min(vals), max(vals)) and len(vals) > 1)
    # residual errors of the best fit (also 2x for metric-level randomization)
    pairs = []
    for run, rf, sf, s, terms, loss in rows:
        pairs.append(dict(run_id=run.run_id, kind=run.kind, leg_id=run.leg_id, start_angle_deg=run.start_angle_deg,
                          axial_load_n=run.axial_load_n, speed_rps=run.speed_rps, torque_nm=run.torque_nm,
                          real_seated=int(rf.seated), sim_seated=int(sf.seated),
                          real_turns_to_seat=getattr(rf, "turns_to_seat", math.nan), sim_turns_to_seat=getattr(sf, "turns_to_seat", math.nan),
                          real_running_nm=getattr(rf, "running", math.nan), sim_running_nm=getattr(sf, "running", math.nan),
                          real_seat_time_s=getattr(rf, "seat_time", math.nan), sim_seat_time_s=getattr(sf, "seat_time", math.nan),
                          curve_rmse_nm=F.curve_rmse(rf, sf) if run.kind == "torque_angle" else math.nan,
                          spin_rmse_turns=F.spin_rmse(rf, sf) if run.kind == "spin" else math.nan,
                          sim_max_pen_mm=1e3 * s["max_pen"], loss=loss))
    with open(os.path.join(out_dir, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader()
        for p in pairs:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in p.items()})

    ta_real = [f.running for r, f in zip(runs, real_feats) if r.kind == "torque_angle" and np.isfinite(f.running)]
    helical_fl = R.helical_frictionloss(np.median(ta_real), np.median([r.speed_rps for r in runs if r.kind == "torque_angle"])) if ta_real else None
    candidate = {k: v for k, v in current.items() if k not in R.FIT_DEFAULTS}
    candidate.update(geom)
    candidate_out = dict(
        utter_params=candidate,
        convex=dict(thread_friction=best["theta"]["thread_friction"], radial_clear=best["theta"]["radial_clear"],
                    solref=[best["theta"]["solref_tc"], 1.0], extra_turn_frictionloss=best["theta"]["frictionloss"],
                    note="thread_convex.add_convex_threads takes radial_clear and solref; thread_friction and "
                         "extra_turn_frictionloss have no argument there yet (friction is fixed at 0.3)"),
        helical=dict(sock_hinge_frictionloss=helical_fl,
                     note="median real running torque minus hinge damping x speed (asset.py: frictionloss 0.03)"),
    )
    json.dump(candidate_out, open(os.path.join(out_dir, "candidate_params.json"), "w"), indent=1)
    json.dump(dict(rule=f"best +- {cfg.get('range_factor', 2.0)} x spread of grid points within "
                        f"{100 * tol:.0f}% of the best loss", params=rand,
                   residual=dict(mean_curve_rmse_nm=_nanmean([p["curve_rmse_nm"] for p in pairs]),
                                 mean_turns_error=_nanmean([abs(p["real_turns_to_seat"] - p["sim_turns_to_seat"]) for p in pairs if p["kind"] == "torque_angle"]),
                                 mean_spin_rmse_turns=_nanmean([p["spin_rmse_turns"] for p in pairs]))),
              open(os.path.join(out_dir, "randomization.json"), "w"), indent=1)
    summary = dict(session=os.path.abspath(session_dir), date=datetime.date.today().isoformat(), round=round_id,
                   n_runs=len(runs), n_conditions=len(conds), n_points=len(results), tau_ref_nm=tau_ref,
                   geometry_from_calipers=geom, clear_prior=prior, best=best, parts=parts,
                   results=sorted(results, key=lambda r: r["loss"]))
    json.dump(summary, open(os.path.join(out_dir, "fit.json"), "w"), indent=1, default=float)

    from real2sim import report
    report.write(out_dir, summary, pairs, candidate_out, json.load(open(os.path.join(out_dir, "randomization.json"))),
                 current, meta, rounds_csv=rounds_csv)
    if verbose:
        print(f"best loss {best['loss']:.4f} at {best['theta']}  parts {parts}")
        print("wrote", out_dir)
    return summary


def _nanmean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else math.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--round", default=None, help="round label for rounds.csv (default: next number)")
    ap.add_argument("--rounds-csv", default=os.path.join(HERE, "rounds.csv"))
    a = ap.parse_args()
    fit(a.session, a.grid, a.out, a.jobs, a.refine, a.round, a.rounds_csv)
