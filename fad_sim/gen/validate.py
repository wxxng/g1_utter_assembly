"""Generate N UTTER variants and run every check on each (MuJoCo CPU).

  python -m fad_sim.gen.validate --n 1000 --workers 4 --out bench/results/w5_variants_<date>.json
  python -m fad_sim.gen.validate --n 8                       # quick look, prints the summary

Writes one JSON (config, code commit, per-variant params and check results, summary) and a
Markdown summary next to it. A variant passes when all six checks pass; a failed variant
keeps the code of the first failing check (e.g. "interaction:jam") and is excluded from
the accepted set (`accepted_ids` in the JSON).
"""
import argparse
import collections
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

from fad_sim.gen import checks
from fad_sim.gen.build import DT, ROOT, compile_variant
from fad_sim.gen.sampler import AXES_YAML, load_axes, nominal, sample


def run_one(v):
    t0 = time.time()
    try:
        m, p, pr = compile_variant(v)
        res = checks.run_all(m, p, pr, v)
    except Exception as e:                       # a build or check crash is a failure, not a stop
        res = {"build": dict(ok=False, reason=f"build:{type(e).__name__}", error=str(e)[:300],
                             tb=traceback.format_exc()[-600:])}
    ok = all(r["ok"] for r in res.values()) and set(res) == set(checks.ORDER)
    first = next((r["reason"] for r in res.values() if not r["ok"]), "")
    return dict(id=v["id"], params={k: x for k, x in v.items() if k != "id"}, ok=ok, reason=first,
                checks=res, wall_s=round(time.time() - t0, 2))


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def summarize(rows, doc):
    n = len(rows)
    npass = sum(r["ok"] for r in rows)
    by_reason = collections.Counter(r["reason"] for r in rows if not r["ok"])
    by_check = collections.Counter(r["reason"].split(":")[0] for r in rows if not r["ok"])
    # failure rate per quartile of each uniform axis: which axis drives failures
    axis_q = {}
    for name, ax in doc["axes"].items():
        if ax["kind"] != "uniform":
            vals = collections.defaultdict(lambda: [0, 0])
            for r in rows:
                vals[str(r["params"][name])][0] += 1
                vals[str(r["params"][name])][1] += (not r["ok"])
            axis_q[name] = {k: f"{f}/{t}" for k, (t, f) in sorted(vals.items())}
            continue
        lo, hi = ax["range"]
        edges = np.linspace(lo, hi, 5)
        q = []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = [r for r in rows if a <= r["params"][name] <= b]
            q.append(f"{sum(not r['ok'] for r in sel)}/{len(sel)}")
        axis_q[name] = q
    inter = [r["checks"]["interaction"] for r in rows if "interaction" in r["checks"] and r["checks"]["interaction"]["ok"]]
    stats = {}
    for key in ("t_seat", "advance_per_turn", "max_penetration", "turns"):
        xs = np.array([c[key] for c in inter if c.get(key) is not None], float)
        if len(xs):
            stats[key] = dict(n=int(len(xs)), mean=float(xs.mean()), p50=float(np.median(xs)),
                              p99=float(np.percentile(xs, 99)), max=float(xs.max()))
    return dict(n=n, n_pass=npass, pass_rate=npass / n if n else float("nan"),
                fail_by_reason=dict(by_reason.most_common()), fail_by_check=dict(by_check.most_common()),
                fail_by_axis_quartile=axis_q, interaction_stats=stats,
                accepted_ids=[r["id"] for r in rows if r["ok"]])


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except Exception:
            return ""
    return dict(commit=run("rev-parse", "HEAD").strip(), dirty=bool(run("status", "--porcelain", "--untracked-files=no").strip()))


def markdown(meta, s, doc):
    L = [f"# UTTER variant validation ({meta['date']})", "",
         f"- commit `{meta['git']['commit'][:10]}`{' (dirty)' if meta['git']['dirty'] else ''}, axes sha256 `{meta['axes_sha256'][:12]}`, seed {meta['seed']}",
         f"- backend: MuJoCo {meta['mujoco']} CPU, dt {meta['dt']} s, {meta['workers']} workers, {meta['wall_s']:.0f} s wall",
         f"- **pass: {s['n_pass']} / {s['n']} ({100 * s['pass_rate']:.1f} %)**", "",
         "## Failures by cause", "", "| cause | count |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in s["fail_by_reason"].items()] or ["| none | 0 |"]
    L += ["", "## Failures per axis quartile (failed / variants in that quarter of the range)", "",
          "| axis | range | Q1 | Q2 | Q3 | Q4 |", "|---|---|---|---|---|---|"]
    for name, q in s["fail_by_axis_quartile"].items():
        ax = doc["axes"][name]
        if ax["kind"] == "uniform":
            L.append(f"| {name} | {ax['range']} | " + " | ".join(q) + " |")
        else:
            L.append(f"| {name} | {ax['values']} | " + ", ".join(f"{k}: {v}" for k, v in q.items()) + " | | | |")
    L += ["", "## Interaction (passed variants)", "", "| metric | n | mean | p50 | p99 | max |", "|---|---|---|---|---|---|"]
    for k, st in s["interaction_stats"].items():
        L.append(f"| {k} | {st['n']} | {st['mean']:.5g} | {st['p50']:.5g} | {st['p99']:.5g} | {st['max']:.5g} |")
    L += ["", "Thresholds (fixed in `fad_sim/gen/checks.py` before the run): idle drift < "
          f"{checks.IDLE_TOL * 1e3} mm over {checks.IDLE_S} s, seated = tip depth > stub_len - {checks.SEAT_MARGIN * 1e3} mm "
          f"within {checks.INTERACT_S} s, advance per turn within {checks.RATE_RTOL * 100:.0f} % of the pitch, "
          f"hold depth loss < {checks.HOLD_TOL * 1e3} mm over {checks.HOLD_S} s.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--axes", default=AXES_YAML)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1)))
    ap.add_argument("--out", default="")
    ap.add_argument("--nominal", action="store_true", help="also run the nominal variant (id -1)")
    a = ap.parse_args()

    doc = load_axes(a.axes)
    seed = doc.get("seed", 0) if a.seed is None else a.seed
    vs = sample(doc, a.n, seed)
    if a.nominal:
        vs = [nominal(doc)] + vs
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, vs, chunksize=1)):
            rows.append(r)
            if (i + 1) % 25 == 0 or i + 1 == len(vs):
                print(f"{i + 1}/{len(vs)} done, {sum(x['ok'] for x in rows)} pass, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: r["id"])
    import mujoco
    meta = dict(date=datetime.date.today().isoformat(), git=git_info(), seed=seed, n=a.n,
                axes_file=os.path.relpath(a.axes, ROOT), axes_sha256=hashlib.sha256(open(a.axes, "rb").read()).hexdigest(),
                mujoco=mujoco.__version__, python=platform.python_version(), dt=DT,
                workers=a.workers, wall_s=time.time() - t0, host=platform.node(), cpu_only=True)
    main_rows = [r for r in rows if r["id"] >= 0]
    s = summarize(main_rows, doc)
    if a.nominal:
        s["nominal"] = next(r for r in rows if r["id"] == -1)
    out = dict(meta=meta, axes=doc, summary=s, variants=rows)
    md = markdown(meta, s, doc)
    print(md)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(_jsonable(out), open(a.out, "w"), separators=(",", ":"))
        open(os.path.splitext(a.out)[0] + ".md", "w").write(md)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
