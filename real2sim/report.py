"""Round report: sim prediction vs measurement, per paired condition (FUSE-style), written as
report.md next to the fit outputs, and one line appended to real2sim/rounds.csv.

The layout follows real2sim/REPORT_TEMPLATE.md; fill the "Decisions" part by hand.
"""
from __future__ import annotations

import csv
import math
import os
from collections import defaultdict

ROUND_COLUMNS = ["round", "date", "session", "n_runs", "loss", "thread_friction", "radial_clear_mm", "solref_tc",
                 "frictionloss", "mean_curve_rmse_nm", "mean_turns_error", "mean_spin_rmse_turns", "seated_gap_pp",
                 "per_condition_gap_pp"]


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def condition_gaps(pairs):
    """Seated rate per condition, real (over legs) vs sim, and the mean absolute gap in pp."""
    by = defaultdict(list)
    for p in pairs:
        key = (p["kind"], p["start_angle_deg"], p["axial_load_n"], p["speed_rps"] if p["kind"] == "torque_angle" else p["torque_nm"])
        by[key].append(p)
    rows = []
    for key, ps in sorted(by.items(), key=lambda kv: str(kv[0])):
        real = sum(p["real_seated"] for p in ps) / len(ps)
        sim = sum(p["sim_seated"] for p in ps) / len(ps)
        rows.append((key, len(ps), real, sim, abs(real - sim) * 100))
    gap = sum(r[4] for r in rows) / len(rows) if rows else math.nan
    return rows, gap


def write(out_dir, summary, pairs, candidate, rand, current, meta, rounds_csv=None):
    best = summary["best"]["theta"]
    rows, gap = condition_gaps(pairs)
    seated_gap = 100 * abs(sum(p["real_seated"] for p in pairs) - sum(p["sim_seated"] for p in pairs)) / max(1, len(pairs))
    res = rand["residual"]
    L = []
    L.append(f"# real2sim round {summary.get('round') or '?'}: {os.path.basename(summary['session'])}\n")
    if meta.get("truth") is not None:
        L.append(f"> Synthetic session (real2sim/synth.py), truth = `{meta['truth']}`. Not a measurement.\n")
    L.append(f"Date {summary['date']} · {summary['n_runs']} runs · {summary['n_conditions']} sim conditions · "
             f"{summary['n_points']} grid points · reference running torque {summary['tau_ref_nm']:.4f} N·m\n")
    L.append("## Fitted parameters\n")
    L.append("| parameter | before (repo) | fitted | spread (near-optimal) | randomization range (2×) | at grid edge |")
    L.append("|---|---|---|---|---|---|")
    from real2sim.rig import FIT_DEFAULTS
    for k, r in rand["params"].items():
        L.append(f"| {k} | {_fmt(FIT_DEFAULTS[k], 5)} | {_fmt(r['best'], 5)} | {_fmt(r['spread'], 5)} | "
                 f"{_fmt(r['low'], 5)} – {_fmt(r['high'], 5)} | {'yes' if r['at_grid_edge'] else 'no'} |")
    L.append(f"\nBest loss {summary['best']['loss']:.4f}; terms {', '.join(f'{k} {v:.3f}' for k, v in summary['parts'].items())}.")
    L.append(f"Helical mode: follower hinge frictionloss {_fmt(candidate['helical']['sock_hinge_frictionloss'], 4)} N·m (repo 0.03).\n")
    if summary["geometry_from_calipers"]:
        L.append("## Geometry from calipers\n")
        L.append("| key | repo | measured | diff (mm or g) |")
        L.append("|---|---|---|---|")
        for k, v in summary["geometry_from_calipers"].items():
            c = current.get(k)
            scale = 1e3
            L.append(f"| {k} | {_fmt(c, 5)} | {_fmt(v, 5)} | {_fmt((v - c) * scale, 2) if c is not None else '–'} |")
        if summary["clear_prior"]:
            c, s = summary["clear_prior"]["radial_clear"]
            L.append(f"\nRadial clearance from calipers: {c * 1e3:.3f} ± {s * 1e3:.3f} mm (prior for the fit).\n")
    L.append("## Sim prediction vs measurement, per condition\n")
    L.append("Seated rate over the legs run at each condition; the sim runs each condition once.\n")
    L.append("| kind | start (deg) | axial load (N) | speed (rps) / torque (N·m) | runs | real seated | sim seated | gap (pp) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (kind, s, f, x), n, real, sim, g in rows:
        L.append(f"| {kind} | {s:g} | {f:g} | {x:g} | {n} | {real:.2f} | {sim:.2f} | {g:.0f} |")
    L.append(f"\nMean per-condition gap **{gap:.1f} pp**; overall seated gap {seated_gap:.1f} pp.\n")
    L.append("## Per run\n")
    L.append("| run | kind | real turns to seat | sim | real running (N·m) | sim | curve RMSE (N·m) | spin RMSE (turns) | sim max pen (mm) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for p in pairs:
        L.append(f"| {p['run_id']} | {p['kind']} | {_fmt(p['real_turns_to_seat'], 2)} | {_fmt(p['sim_turns_to_seat'], 2)} | "
                 f"{_fmt(p['real_running_nm'], 4)} | {_fmt(p['sim_running_nm'], 4)} | {_fmt(p['curve_rmse_nm'], 4)} | "
                 f"{_fmt(p['spin_rmse_turns'], 2)} | {_fmt(p['sim_max_pen_mm'], 3)} |")
    L.append("\n## Residual error after the fit\n")
    L.append(f"- torque curve RMSE: {_fmt(res['mean_curve_rmse_nm'], 4)} N·m")
    L.append(f"- turns-to-seat error: {_fmt(res['mean_turns_error'], 3)} turn")
    L.append(f"- spin turns(t) RMSE: {_fmt(res['mean_spin_rmse_turns'], 3)} turn\n")
    L.append("## Decisions (fill in)\n")
    L.append("- Adopt the candidate? (re-run gates G1–G5 with it first)\n- What to measure next round:\n")
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(L) + "\n")

    if rounds_csv:
        exists = os.path.exists(rounds_csv)
        n = 0
        if exists:
            with open(rounds_csv) as f:
                n = sum(1 for _ in csv.DictReader(f))
        with open(rounds_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROUND_COLUMNS)
            if not exists:
                w.writeheader()
            w.writerow(dict(round=summary.get("round") or n + 1, date=summary["date"], session=os.path.basename(summary["session"]),
                            n_runs=summary["n_runs"], loss=f"{summary['best']['loss']:.4f}",
                            thread_friction=best["thread_friction"], radial_clear_mm=f"{best['radial_clear'] * 1e3:.3f}",
                            solref_tc=best["solref_tc"], frictionloss=best["frictionloss"],
                            mean_curve_rmse_nm=_fmt(res["mean_curve_rmse_nm"], 4), mean_turns_error=_fmt(res["mean_turns_error"], 3),
                            mean_spin_rmse_turns=_fmt(res["mean_spin_rmse_turns"], 3), seated_gap_pp=f"{seated_gap:.1f}",
                            per_condition_gap_pp=f"{gap:.1f}"))
