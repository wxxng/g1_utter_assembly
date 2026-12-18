"""Check the checks: the nominal variant passes, and each injected defect is caught by its check.

  python -m fad_sim.gen.selftest [--log bench/results/ci_gen_selftest.json]
  CPU, under 10 s; exit code 1 on any mismatch. --log writes {"G7": {...}} for gates.py --judge.

This is the W5 gate (G7 in bench/gates.yaml): a checker that passes broken assets, or
fails the upstream asset, is wrong regardless of the variant pass rate.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from fad_sim.gen import checks
from fad_sim.gen.build import compile_variant
from fad_sim.gen.sampler import load_axes, nominal

# (name, overrides of the nominal variant, expected failure code; "" = must pass everything)
CASES = [
    ("nominal", {}, ""),
    ("ridges_miss", {"thread_radial_clear": 0.0025}, "conformance:no_ridge_overlap"),
    ("boss_outside_top", {"socket_dx": 0.006}, "conformance:boss_outside_top"),
    ("legs_through_top", {"_fault": "legs_through_top"}, "collider:initial_penetration"),
    ("missing_thread_piece", {"_fault": "missing_thread_piece"}, "collider:piece_count"),
    ("extra_joint", {"_fault": "extra_joint"}, "articulation:joints"),
    ("floating_top", {"_fault": "floating_top"}, "idle:drift"),
    ("leg_beside_socket", {"start_offset": 0.02}, "interaction:off_axis"),
]


def first_failure(res):
    return next((r["reason"] for r in res.values() if not r["ok"]), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    base = nominal(load_axes())
    bad = 0
    results = {}
    for name, over, want in CASES:
        t0 = time.time()
        v = dict(base, **over)
        m, p, pr = compile_variant(v)
        res = checks.run_all(m, p, pr, v)
        got = first_failure(res)
        if want == "" and set(res) != set(checks.ORDER):
            got = got or "incomplete"
        ok = got == want
        bad += not ok
        results[name] = dict(expected=want, got=got, ok=ok)
        print(f"{'ok  ' if ok else 'FAIL'} {name:22s} expected {want or 'pass':32s} got {got or 'pass':32s} ({time.time() - t0:.1f} s)", flush=True)
        if name == "nominal":
            it = res.get("interaction", {})
            print(f"     nominal: seat t {it.get('t_seat')}, advance/turn {1e3 * it.get('advance_per_turn', np.nan):.3f} mm, "
                  f"max penetration {1e3 * it.get('max_penetration', np.nan):.3f} mm, idle drift {1e3 * res['idle']['max_drift']:.2e} mm")
    print(f"{len(CASES) - bad}/{len(CASES)} cases as expected")
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump({"G7": {"selftest_cases_as_expected": len(CASES) - bad, "cases": results}}, open(a.log, "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
