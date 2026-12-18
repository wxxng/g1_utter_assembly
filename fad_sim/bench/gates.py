"""Load and check bench/gates.yaml, and judge a results JSON against it.

  python -m fad_sim.bench.gates --check                 # schema check (CPU CI)
  python -m fad_sim.bench.gates --list                  # table of gates
  python -m fad_sim.bench.gates --judge results.json    # {"G2": {"seated_fraction": 0.985}, ...}

The runner that executes gates and benches is fad_sim/bench/run.py; this file owns the format.
"""
import argparse, json, operator, os, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GATES_YAML = os.path.join(ROOT, "bench", "gates.yaml")
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
REQUIRED = ("id", "title", "owner", "device", "backend")


def load(path=GATES_YAML):
    with open(path) as f:
        return yaml.safe_load(f)


def criteria(g):
    """List of (metric, op, threshold) for a gate; threshold None means not set yet."""
    if "metrics" in g:
        return [(c["metric"], c["op"], c.get("threshold")) for c in g["metrics"]]
    return [(g["metric"], g["op"], g.get("threshold"))]


def check(doc):
    errs, seen = [], set()
    if doc.get("version") != 1:
        errs.append("version must be 1")
    for g in doc.get("gates", []):
        gid = g.get("id", "?")
        for k in REQUIRED:
            if k not in g:
                errs.append(f"{gid}: missing {k}")
        if gid in seen:
            errs.append(f"{gid}: duplicate id")
        seen.add(gid)
        if g.get("device") not in ("cpu", "gpu"):
            errs.append(f"{gid}: device must be cpu or gpu")
        if g.get("backend") not in ("mjwarp", "newton", "both"):
            errs.append(f"{gid}: backend must be mjwarp, newton or both")
        try:
            for metric, op, thr in criteria(g):
                if op not in OPS:
                    errs.append(f"{gid}: bad op {op!r} for {metric}")
                if thr is None and not g.get("threshold_tbd"):
                    errs.append(f"{gid}: {metric} has no threshold and threshold_tbd is not set")
        except KeyError as e:
            errs.append(f"{gid}: missing {e}")
    for b in doc.get("benches", []):                 # logged measurements, no pass/fail (W3)
        bid = b.get("id", "?")
        for k in ("id", "title", "owner"):
            if k not in b:
                errs.append(f"bench {bid}: missing {k}")
        if bid in seen:
            errs.append(f"bench {bid}: duplicate id")
        seen.add(bid)
    return errs


def judge(doc, results):
    """results: {gate_id: {metric: value}}. Returns {gate_id: True/False/None (not run or no threshold)}."""
    out = {}
    for g in doc["gates"]:
        r = results.get(g["id"])
        if r is None:
            out[g["id"]] = None
            continue
        oks = []
        for metric, op, thr in criteria(g):
            if thr is None or metric not in r:
                oks.append(None)
            else:
                oks.append(bool(OPS[op](r[metric], thr)))
        out[g["id"]] = None if None in oks else all(oks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default=GATES_YAML)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--judge", default="")
    a = ap.parse_args()
    doc = load(a.gates)
    errs = check(doc)
    if a.check or errs:
        for e in errs:
            print("ERROR", e)
        print(f"{len(doc.get('gates', []))} gates, {len(errs)} errors")
        if errs:
            sys.exit(1)
    if a.list:
        for g in doc["gates"]:
            crit = ", ".join(f"{m} {o} {t if t is not None else 'TBD'}" for m, o, t in criteria(g))
            print(f"{g['id']:4} {g['owner']:3} {g['device']:4} {g['backend']:7} {g['title']}: {crit}")
    if a.judge:
        res = judge(doc, json.load(open(a.judge)))
        for gid, ok in res.items():
            print(gid, {True: "PASS", False: "FAIL", None: "-"}[ok])
        sys.exit(0 if all(v is not False for v in res.values()) else 1)


if __name__ == "__main__":
    main()
