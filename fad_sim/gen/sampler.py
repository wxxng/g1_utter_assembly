"""Sample UTTER variants from the axes in axes.yaml.

  from fad_sim.gen.sampler import load_axes, nominal, sample
  axes = load_axes(); vs = sample(axes, 1000)       # list of dicts, vs[i]["id"] == i

Uniform axes use a Latin hypercube (each axis's range is cut into n strata and every stratum
is used once), choice axes a balanced shuffle. The seed comes from axes.yaml unless given,
so variant i of a run is reproducible from (axes.yaml, seed, n).
"""
import os

import numpy as np
import yaml

AXES_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "axes.yaml")


def load_axes(path=AXES_YAML):
    with open(path) as f:
        doc = yaml.safe_load(f)
    if doc.get("version") != 1:
        raise ValueError(f"{path}: version must be 1")
    for name, ax in doc["axes"].items():
        if ax["kind"] == "uniform":
            lo, hi = ax["range"]
            if not lo <= ax["nominal"] <= hi:
                raise ValueError(f"{name}: nominal {ax['nominal']} outside {ax['range']}")
        elif ax["kind"] == "choice":
            if ax["nominal"] not in ax["values"]:
                raise ValueError(f"{name}: nominal {ax['nominal']} not in {ax['values']}")
        else:
            raise ValueError(f"{name}: unknown kind {ax['kind']}")
    return doc


def nominal(doc):
    v = {name: ax["nominal"] for name, ax in doc["axes"].items()}
    v["id"] = -1
    return v


def sample(doc, n, seed=None):
    rng = np.random.default_rng(doc.get("seed", 0) if seed is None else seed)
    cols = {}
    for name, ax in doc["axes"].items():
        if ax["kind"] == "uniform":
            lo, hi = ax["range"]
            u = (rng.permutation(n) + rng.random(n)) / n       # one point per stratum
            cols[name] = lo + (hi - lo) * u
        else:
            vals = ax["values"]
            cols[name] = rng.permutation(np.resize(np.array(vals, dtype=object), n))
    out = []
    for i in range(n):
        v = {name: (float(c[i]) if doc["axes"][name]["kind"] == "uniform" else c[i]) for name, c in cols.items()}
        v["id"] = i
        out.append(v)
    return out
