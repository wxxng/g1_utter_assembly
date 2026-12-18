"""Features computed the same way from a real run and from its paired sim run.

Torque-angle runs are compared against the angle still to go before the seat, so that the
unknown phase between the hand-found click and the thread start cannot shift the curves:
  curve          mean torque in BIN_DEG bins of "angle before seat" (sensor-rate independent)
  running        median of the curve: the torque that drives the thread along
  turns_to_seat  seat angle / 2 pi, counted from the start of the run
Spin runs (constant torque) are compared by turns(t) and by when (or whether) they seat.

The seat is found from the signals alone (no depth needed): torque-angle runs seat where the
binned torque first exceeds max(SEAT_FACTOR x running, running + SEAT_MARGIN) (capped at 0.8 x the
run's stop torque; at least 2 x running) and stays above, after at least MIN_SEAT_FRAC of the travel,
spin runs where the turning stops for good.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BIN_DEG = 15.0
SEAT_FACTOR = 4.0
SEAT_MARGIN = 0.08            # N m
SKIP_BEFORE_SEAT_DEG = 20.0
SKIP_START_DEG = 30.0         # the driver getting up to speed
MIN_SEAT_FRAC = 0.6           # a stop before 0.6 x the travel turns is a jam (cross-thread), not the seat   # last bit before the seat: compliance of the collar, not thread friction


@dataclass
class TAFeatures:
    seated: bool
    turns_to_seat: float
    running: float                 # N m
    before_seat_deg: np.ndarray    # bin centres, deg before the seat (> 0)
    curve: np.ndarray              # N m


@dataclass
class SpinFeatures:
    seated: bool
    seat_time: float               # s (nan if not seated)
    t: np.ndarray                  # s, grid
    turns: np.ndarray              # turns at t


def _binned(angle, torque, bin_rad):
    k = np.floor(angle / bin_rad).astype(int)
    ok = np.isfinite(torque)
    k, torque = k[ok], torque[ok]
    if k.size == 0:
        return np.zeros(0), np.zeros(0)
    ks = np.arange(k.min(), k.max() + 1)
    sums = np.bincount(k - k.min(), weights=torque, minlength=ks.size)
    cnt = np.bincount(k - k.min(), minlength=ks.size)
    with np.errstate(invalid="ignore"):
        mean = sums / cnt
    return (ks + 0.5) * bin_rad, mean


def torque_angle_features(angle, torque, travel_turns=4.4, torque_stop=math.inf) -> TAFeatures:
    a, q = _binned(np.asarray(angle), np.asarray(torque), math.radians(BIN_DEG))
    keep = np.isfinite(q) & (a > math.radians(SKIP_START_DEG))
    a, q = a[keep], q[keep]
    if a.size < 4:
        return TAFeatures(False, math.nan, math.nan, np.zeros(0), np.zeros(0))
    # running level from the middle of the engaged stretch (robust to the seat spike)
    run0 = float(np.median(q[: max(3, int(0.7 * q.size))]))
    # the run stops at torque_stop, so the seat rise is looked for below it
    thr = min(max(SEAT_FACTOR * run0, run0 + SEAT_MARGIN), 0.8 * torque_stop)
    if thr < 2 * run0:
        return TAFeatures(False, math.nan, run0, np.zeros(0), np.zeros(0))   # stop too close to running
    above = q > thr
    seat_i = None
    for i in range(q.size):
        if above[i:].all():
            seat_i = i
            break
    if seat_i is None or seat_i == 0:
        return TAFeatures(False, math.nan, run0, np.zeros(0), np.zeros(0))
    seat = a[seat_i] - math.radians(BIN_DEG) / 2
    if seat < 2 * math.pi * MIN_SEAT_FRAC * travel_turns:
        return TAFeatures(False, math.nan, run0, np.zeros(0), np.zeros(0))   # stopped early: a jam
    before = seat - a[:seat_i]
    sel = (before > math.radians(SKIP_BEFORE_SEAT_DEG)) & (before < 2 * math.pi * (travel_turns - 0.25))
    curve = q[:seat_i][sel]
    running = float(np.median(curve)) if curve.size else run0
    return TAFeatures(True, seat / (2 * math.pi), running, np.degrees(before[sel]), curve)


def spin_features(t, angle, dt_grid=0.05, stop_deg=5.0, stop_s=0.5) -> SpinFeatures:
    t, angle = np.asarray(t), np.asarray(angle)
    grid = np.arange(0.0, t[-1] + 1e-9, dt_grid)
    turns = np.interp(grid, t, angle) / (2 * math.pi)
    # seated = the turning stopped for good after real progress (>= 1 turn)
    n = max(1, int(round(stop_s / dt_grid)))
    seat_t = math.nan
    if turns[-1] >= 1.0 and grid.size > n:
        moving = np.abs(turns[n:] - turns[:-n]) * 360 > stop_deg
        if not moving[-1]:
            last_move = np.nonzero(moving)[0]
            seat_t = float(grid[last_move[-1] + n]) if last_move.size else 0.0
    return SpinFeatures(not math.isnan(seat_t), seat_t, grid, turns)


def curve_rmse(fa: TAFeatures, fb: TAFeatures):
    """RMSE (N m) of two torque curves on their common 'angle before seat' bins."""
    if fa.curve.size == 0 or fb.curve.size == 0:
        return math.nan
    common = np.intersect1d(np.round(fa.before_seat_deg, 3), np.round(fb.before_seat_deg, 3))
    if common.size < 3:
        return math.nan
    ia = np.isin(np.round(fa.before_seat_deg, 3), common)
    ib = np.isin(np.round(fb.before_seat_deg, 3), common)
    return float(np.sqrt(np.mean((fa.curve[ia] - fb.curve[ib]) ** 2)))


def spin_rmse(fa: SpinFeatures, fb: SpinFeatures, horizon=None):
    """RMSE (turns) of turns(t) over the shorter record (each held at its last value)."""
    T = min(fa.t[-1], fb.t[-1]) if horizon is None else horizon
    g = np.arange(0.0, T + 1e-9, 0.05)
    a = np.interp(g, fa.t, fa.turns)
    b = np.interp(g, fb.t, fb.turns)
    return float(np.sqrt(np.mean((a - b) ** 2)))
