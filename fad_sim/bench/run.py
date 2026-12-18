"""Gate runner: runs W3's gates (G4, G5) and benches (throughput, spin, chain) from bench/gates.yaml,
judges the gates and writes one results JSON plus a Markdown table.

  python -m fad_sim.bench.run --backend cpu --preset smoke --out bench/results/ci_bench_smoke.json    # CPU CI
  python -m fad_sim.bench.run --backend mjwarp --device cuda:0 --preset full --run-dir runs/w3/<run>  # GPU job

--preset full takes each gate's params from gates.yaml (nworld, seconds, ...) and each bench's from its
`benches:` entry; --preset smoke is a few-world, short version for CPU CI (numbers are not gate values).
--only selects items (e.g. G4,chain). With --run-dir the run dir gets code_commit.txt, code.diff,
results.json and results.md. A gate whose bound is not set yet (threshold_tbd) is reported, not judged.
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

from . import backend as B
from . import gates as G
from . import scene as S

ITEMS = ("G4", "G5", "throughput", "spin", "chain")

SMOKE = {
    "G4": dict(nworld=2, seconds=1.0),
    "G5": dict(nworld=1, seconds=0.5),
    "throughput": dict(nworld=[1, 2], iters=50),
    "spin": dict(torque=[0.05], friction=[0.3], solref=[0.0015], clearance=[0.0003], yaws=1, seconds=2.5),
    "chain": dict(nworld=1, budget_s=30.0),
}


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=S.ROOT, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def meta(a):
    import mujoco
    v = dict(mujoco=mujoco.__version__)
    if a.backend == "mjwarp":
        import warp, mujoco_warp
        v.update(warp=warp.__version__, mujoco_warp=getattr(mujoco_warp, "__version__", "?"))
    commit = _git("rev-parse", "HEAD").strip()
    return dict(commit=commit, dirty=bool(_git("status", "--porcelain", "--untracked-files=no").strip()),
                date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                run_id=a.run_id or os.environ.get("SLURM_JOB_ID", ""), backend=a.backend, device=a.device,
                preset=a.preset, python=platform.python_version(), versions=v, argv=sys.argv)


def params_for(item, doc, preset):
    if preset == "smoke":
        return dict(SMOKE[item])
    if item in ("G4", "G5"):
        g = next(x for x in doc["gates"] if x["id"] == item)
        return dict(g.get("params", {}))
    b = next(x for x in doc.get("benches", []) if x["id"] == item)
    return dict(b.get("params", {}))


def run_item(item, p, a):
    from . import checks, throughput, spin, chain
    dev = a.device
    if item == "G4":
        m = S.build()
        be = B.make(a.backend, m, p["nworld"], S.thread_mask(m), dev, nconmax=a.nconmax, njmax=a.njmax)
        return checks.g4_penetration(be, p.get("seconds", 2.0), p.get("push_N", 2.0))
    if item == "G5":
        m = S.build()
        be = B.make(a.backend, m, p["nworld"], S.thread_mask(m), dev, nconmax=a.nconmax, njmax=a.njmax)
        return checks.g5_idle(be, p.get("seconds", 2.0), tuple(p.get("scenarios", ("initial", "seated"))))
    if item == "throughput":
        return throughput.sweep(a.backend, p["nworld"], dev, p.get("scene"), p.get("iters", 200),
                                nconmax=a.nconmax, njmax=a.njmax)
    if item == "spin":
        return spin.grid(a.backend, p["torque"], p["friction"], p["solref"], p["clearance"], p.get("yaws", 4),
                         p.get("seconds", 6.0), p.get("push_N", 0.0), dev, nconmax=a.nconmax, njmax=a.njmax)
    if item == "chain":
        m = S.build(hand=True)
        be = B.make(a.backend, m, p["nworld"], S.thread_mask(m), dev, nconmax=a.nconmax, njmax=a.njmax)
        return chain.run(be, tuple(p.get("order", (0, 1, 2, 3))), p.get("budget_s", 30.0), p.get("seed", 0))
    raise ValueError(item)


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def table(res, doc):
    lines = ["| Gate | Metric | Value | Bound | Result |", "|---|---|---|---|---|"]
    for gid, r in res["gates"].items():
        g = next(x for x in doc["gates"] if x["id"] == gid)
        for metric, op, thr in G.criteria(g):
            ok = res["judge"].get(gid)
            lines.append(f"| {gid} | {metric} | {_fmt(r.get(metric))} | {op} {thr if thr is not None else 'TBD'} | "
                         f"{ {True: 'PASS', False: 'FAIL', None: '-'}[ok] } |")
        for extra in g.get("also_log", []):
            lines.append(f"| {gid} | {extra} | {_fmt(r.get(extra))} | (logged) | |")
        for sc, v in r.get("scenarios", {}).items():
            lines.append(f"| {gid} | {sc}: max_body_drift_mm (worst body {v['worst_body']}, rot {v['max_rot_deg']:.3g} deg) | "
                         f"{_fmt(v['max_body_drift_mm'])} | (scenario) | |")
    b = res["benches"]
    if "throughput" in b:
        lines += ["", "| nworld | physics steps/s | x real time | contacts/world (max) | overflow steps | GPU used (GB) |",
                  "|---|---|---|---|---|---|"]
        for r in b["throughput"]["rows"]:
            lines.append(f"| {r['nworld']} | {r['physics_steps_per_s']} | {r['realtime_x']} | {r['ncon_max_per_world']} | "
                         f"{r['overflow_steps']} | {r.get('gpu_used_gb', '-')} |")
    if "spin" in b:
        lines += ["", "| torque N m | friction | solref s | clearance mm | advance/turn / pitch | turns/s | seated | jammed | n |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in b["spin"]["rows"]:
            lines.append(f"| {r['torque']} | {r['friction']} | {r['solref']} | {1000 * r['clearance']:.2f} | "
                         f"{_fmt(r['advance_per_turn_over_pitch'])} | {_fmt(r['turns_per_s_engaged'])} | "
                         f"{_fmt(r['seated_fraction'])} | {_fmt(r['jammed_fraction'])} | {r['n']} |")
    if "chain" in b:
        c = b["chain"]
        lines += ["", "| chain success | legs completed / failed / unfinished / undone | leg success | leg success ^4 | chain time (s, median) | screw work per chain (J) |",
                  "|---|---|---|---|---|---|",
                  f"| {c['chain_success']} ({_fmt(c['chain_success_rate'])}) | {c['completed']} / {c['failed']} / {c['unfinished']} / {c['undone']} of {c['legs']} | "
                  f"{_fmt(c['leg_success_rate'])} | {_fmt(c['leg_success_rate_pow4'])} | {_fmt(c['chain_time_s_median'])} | {_fmt(c['screw_work_J_per_chain_median'])} |"]
    m = res["meta"]
    lines += ["", f"Source: commit `{m['commit'][:10]}`{' (dirty)' if m['dirty'] else ''}, run `{m['run_id'] or '-'}`, "
                  f"{m['date_utc']}, backend {m['backend']} {m['device'] or ''}, preset {m['preset']}."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu", choices=["cpu", "mjwarp", "newton"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--preset", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--only", default=",".join(ITEMS))
    ap.add_argument("--gates", default=G.GATES_YAML)
    ap.add_argument("--out", default="")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--nconmax", type=int, default=1024)
    ap.add_argument("--njmax", type=int, default=1024)
    a = ap.parse_args()
    doc = G.load(a.gates)
    errs = G.check(doc)
    if errs:
        sys.exit("gates.yaml: " + "; ".join(errs))
    res = dict(meta=meta(a), params={}, gates={}, benches={}, wall_s={})
    for item in [x.strip() for x in a.only.split(",") if x.strip()]:
        assert item in ITEMS, f"unknown item {item}; one of {ITEMS}"
        p = params_for(item, doc, a.preset)
        print(f"== {item} {json.dumps(p)}", flush=True)
        t0 = time.time()
        r = run_item(item, p, a)
        res["params"][item] = p; res["wall_s"][item] = round(time.time() - t0, 1)
        (res["gates"] if item.startswith("G") else res["benches"])[item] = r
    res["judge"] = {k: v for k, v in G.judge(doc, res["gates"]).items() if k in res["gates"]}
    md = table(res, doc)
    print(md)
    outs = []
    if a.run_dir:
        os.makedirs(a.run_dir, exist_ok=True)
        open(os.path.join(a.run_dir, "code_commit.txt"), "w").write(res["meta"]["commit"] + "\n")
        open(os.path.join(a.run_dir, "code.diff"), "w").write(_git("diff", "HEAD"))
        outs.append(os.path.join(a.run_dir, "results.json"))
    if a.out:
        outs.append(a.out)
    for o in outs:
        os.makedirs(os.path.dirname(os.path.abspath(o)), exist_ok=True)
        json.dump(res, open(o, "w"), indent=1, default=float)
        open(os.path.splitext(o)[0] + ".md", "w").write(md + "\n")
    sys.exit(1 if any(v is False for v in res["judge"].values()) and a.preset == "full" else 0)


if __name__ == "__main__":
    main()
