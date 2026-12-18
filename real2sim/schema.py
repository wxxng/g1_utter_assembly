"""CSV formats of a measurement session and the loaders that check them.

A session is one folder, real2sim/data/<YYYY-MM-DD>[_<tag>]/, holding

  session.json     who, when, which table set, which instruments (free-form, see templates/)
  dimensions.csv   one row per caliper / scale reading
  runs.csv         one row per torque-angle or spin run (the conditions the sim replays)
  samples.csv      the time series of every run, long format (run_id, t_s, ...)

Units are written in the column names. Angles and torques are positive in the tightening
direction. Blank cells are allowed where a column says "optional".
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np

DIMENSION_COLUMNS = ["part", "part_id", "quantity", "trial", "value", "unit", "instrument", "note"]
# quantity -> (part, unit, what to measure); the protocol explains how
QUANTITIES = {
    "thread_major_d": ("leg", "mm", "outer diameter over the male thread crests"),
    "thread_minor_d": ("leg", "mm", "core diameter at the male thread root"),
    "pitch_span": ("leg", "mm", "axial length spanned by n_pitches crests, crest to crest; give n in note as n=<int>"),
    "thread_len": ("leg", "mm", "threaded stub length, collar face to tip"),
    "collar_d": ("leg", "mm", "collar (shoulder) diameter"),
    "leg_len": ("leg", "mm", "foot to collar face"),
    "mass": ("leg", "g", "leg mass"),
    "turns_to_seat": ("leg", "turn", "turns from the click (0 deg) to the seat, counted by hand"),
    "bore_d": ("socket", "mm", "socket bore at the female thread crests"),
    "socket_depth": ("socket", "mm", "mouth to the socket floor"),
    "boss_d": ("socket", "mm", "outer diameter of the corner boss"),
    "top_mass": ("top", "g", "tabletop mass"),
}

RUN_COLUMNS = ["run_id", "kind", "leg_id", "socket_id", "start_angle_deg", "axial_load_n", "speed_rps", "torque_nm",
               "extra_inertia_kgm2", "torque_stop_nm", "seated", "operator", "note"]
RUN_KINDS = ("torque_angle", "spin")
SAMPLE_COLUMNS = ["run_id", "t_s", "angle_deg", "torque_nm", "depth_mm"]


@dataclass
class Run:
    run_id: str
    kind: str
    leg_id: int
    socket_id: int
    start_angle_deg: float
    axial_load_n: float
    speed_rps: float          # torque_angle: nominal drive speed
    torque_nm: float          # spin: applied constant torque
    extra_inertia: float      # spin: spool + string + hanging mass about the axis (kg m^2)
    torque_stop: float        # torque_angle: torque at which the driver / operator stopped (N m)
    seated: bool | None       # operator's call (blank = unknown)
    t: np.ndarray
    angle: np.ndarray         # rad from the run start
    torque: np.ndarray        # N m (nan for spin)
    depth: np.ndarray         # m (nan where not measured)

    def condition(self):
        """What the sim must replay. Runs with the same condition share one sim run."""
        if self.kind == "torque_angle":
            return ("torque_angle", round(self.start_angle_deg, 1), round(self.axial_load_n, 2), round(self.speed_rps, 3), round(self.torque_stop, 3))
        return ("spin", round(self.start_angle_deg, 1), round(self.axial_load_n, 2), round(self.torque_nm, 4),
                round(self.extra_inertia, 8))


def _f(x, default=math.nan):
    x = (x or "").strip()
    return float(x) if x else default


def read_csv(path, columns):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(row for row in f if not row.lstrip().startswith("#")))
    if rows:
        missing = [c for c in columns if c not in rows[0]]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
    return rows


def load_dimensions(folder):
    path = os.path.join(folder, "dimensions.csv")
    if not os.path.exists(path):
        return []
    rows = read_csv(path, DIMENSION_COLUMNS)
    for r in rows:
        q = r["quantity"]
        if q not in QUANTITIES:
            raise ValueError(f"dimensions.csv: unknown quantity {q!r}; known: {sorted(QUANTITIES)}")
        want = QUANTITIES[q][1]
        if r["unit"] != want:
            raise ValueError(f"dimensions.csv: {q} must be in {want}, got {r['unit']!r}")
        r["value"] = float(r["value"])
    return rows


def load_runs(folder) -> list[Run]:
    runs = read_csv(os.path.join(folder, "runs.csv"), RUN_COLUMNS)
    samples = read_csv(os.path.join(folder, "samples.csv"), SAMPLE_COLUMNS)
    by_run: dict[str, list] = {}
    for s in samples:
        by_run.setdefault(s["run_id"], []).append(s)
    out = []
    for r in runs:
        if r["kind"] not in RUN_KINDS:
            raise ValueError(f"runs.csv: run {r['run_id']}: kind must be one of {RUN_KINDS}")
        ss = by_run.get(r["run_id"])
        if not ss:
            raise ValueError(f"samples.csv: no samples for run {r['run_id']}")
        t = np.array([_f(s["t_s"]) for s in ss])
        o = np.argsort(t)
        arr = lambda k, scale=1.0: np.array([_f(s[k]) * scale for s in ss])[o]
        run = Run(r["run_id"], r["kind"], int(r["leg_id"]), int(r["socket_id"]), _f(r["start_angle_deg"], 0.0),
                  _f(r["axial_load_n"]), _f(r["speed_rps"]), _f(r["torque_nm"]), _f(r["extra_inertia_kgm2"], 0.0), _f(r["torque_stop_nm"], 1.0),
                  None if not r["seated"].strip() else r["seated"].strip() in ("1", "true", "yes", "y"),
                  t[o], arr("angle_deg", math.pi / 180), arr("torque_nm"), arr("depth_mm", 1e-3))
        if math.isnan(run.axial_load_n):
            raise ValueError(f"runs.csv: run {run.run_id}: axial_load_n is required")
        if run.kind == "torque_angle" and (math.isnan(run.speed_rps) or np.isnan(run.torque).all()):
            raise ValueError(f"run {run.run_id}: torque_angle needs speed_rps and torque_nm samples")
        if run.kind == "spin" and math.isnan(run.torque_nm):
            raise ValueError(f"run {run.run_id}: spin needs torque_nm in runs.csv")
        out.append(run)
    return out


def load_session(folder):
    path = os.path.join(folder, "session.json")
    meta = json.load(open(path)) if os.path.exists(path) else {}
    return meta, load_dimensions(folder), load_runs(folder)


def write_rows(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def dimension_stats(rows):
    """quantity -> (mean, std, n) over all parts and trials, in SI units (m, kg, turn).
    pitch comes from pitch_span / n (n=<int> in the note)."""
    vals: dict[str, list] = {}
    for r in rows:
        q, v = r["quantity"], r["value"]
        if q == "pitch_span":
            n = int(next(t.split("=")[1] for t in r["note"].replace(",", " ").split() if t.startswith("n=")))
            q, v = "pitch", v / n
        unit = QUANTITIES.get(q, (None, "mm"))[1]
        si = {"mm": 1e-3, "g": 1e-3, "turn": 1.0}[unit]
        vals.setdefault(q, []).append(v * si)
    return {q: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for q, v in vals.items()}


def dims_to_params(stats: dict, current: dict) -> tuple[dict, dict]:
    """Map measured dimensions onto utter_params.json keys (thread_convex conventions):

      pitch        = pitch_span / n
      stub_r       = thread_minor_d / 2 + 2 mm     (thread_convex: male root = stub_r - 2 mm)
      sock_r       = thread_major_d / 2 + radial clearance   (female root, the bore wall)
      radial_clear = (bore_d - thread_minor_d) / 2  (female crest to male root; prior for the fit)
      stub_len, sock_depth, collar_r, boss_r, leg_len, mass_leg, mass_top: direct
      travel       = turns_to_seat * pitch
    Returns (params, prior) where prior holds the measured radial clearance and its spread."""
    p, prior = {}, {}
    g = lambda q: stats[q][0] if q in stats else None
    if g("pitch"): p["pitch"] = g("pitch")
    if g("thread_minor_d"): p["stub_r"] = g("thread_minor_d") / 2 + 0.002
    if g("bore_d") and g("thread_minor_d"):
        c = (g("bore_d") - g("thread_minor_d")) / 2
        s = math.hypot(stats["bore_d"][1], stats["thread_minor_d"][1]) / 2
        prior["radial_clear"] = (c, s)
        if g("thread_major_d"): p["sock_r"] = g("thread_major_d") / 2 + max(c, 0.0)
    if g("thread_len"): p["stub_len"] = g("thread_len")
    if g("socket_depth"): p["sock_depth"] = g("socket_depth")
    if g("collar_d"): p["collar_r"] = g("collar_d") / 2
    if g("boss_d"): p["boss_r"] = g("boss_d") / 2
    if g("leg_len"): p["leg_len"] = g("leg_len")
    if g("mass"): p["mass_leg"] = g("mass")
    if g("top_mass"): p["mass_top"] = g("top_mass")
    if g("turns_to_seat"): p["travel"] = g("turns_to_seat") * p.get("pitch", current["pitch"])
    return p, prior
