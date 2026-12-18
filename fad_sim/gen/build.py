"""Build one UTTER variant as a MuJoCo model, reusing g1_utter/ without editing it.

g1_utter/asset.py and g1_utter/thread_convex.py read their dimensions from module-level
dicts (asset.P, thread_convex.P). `patched_params` swaps the variant's values into both
for the duration of a build and restores them afterwards; asset.build() writes the MJCF
and meshes into a temporary folder instead of assets/utter/. One process builds one
variant at a time (validate.py uses a process pool), so the patch is not shared.

The result is the "convex" coupling scene of tests/test_convex_thread.py: UTTER + floor,
the top upside down, four free legs, thread pieces on every leg and socket.
"""
import contextlib
import copy
import io
import math
import os
import shutil
import tempfile

import mujoco
import numpy as np

from g1_utter import asset as _asset
from g1_utter import robot as _robot
from g1_utter import thread_convex as _tc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENE_XML = os.path.join(ROOT, "assets", "utter", "scene.xml")
BOSS_INSET = 0.028          # boss centre inset from the table edge (upstream: 0.29 - 0.262)
THREAD_SOLREF = (0.0015, 1.0)
DT = 0.001


def asset_params(v):
    """g1_utter asset.P for variant v (copies the upstream dict, overrides the varied keys)."""
    p = copy.deepcopy(_asset.P)
    for k in ("L", "W", "mass_top", "mass_leg"):
        if k in v:
            p[k] = float(v[k])
    p["boss_xy"] = (p["L"] / 2 - BOSS_INSET + float(v.get("socket_dx", 0.0)),
                    p["W"] / 2 - BOSS_INSET + float(v.get("socket_dy", 0.0)))
    p["leg_len"] = p["H"] - p["boss_h"]
    return p


@contextlib.contextmanager
def patched_params(p):
    saved_a, saved_t = dict(_asset.P), dict(_tc.P)
    saved_pitch = _tc.PITCH
    try:
        _asset.P.clear(); _asset.P.update(p)
        _tc.P.clear(); _tc.P.update({k: (list(x) if isinstance(x, tuple) else x) for k, x in p.items()})
        _tc.PITCH = p["pitch"]
        yield
    finally:
        _asset.P.clear(); _asset.P.update(saved_a)
        _tc.P.clear(); _tc.P.update(saved_t)
        _tc.PITCH = saved_pitch


def quat_z(a):
    return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


def top_footprint_ymax(p, v):
    """Largest world y of the (yawed, shifted) top footprint."""
    a = float(v.get("top_yaw", 0.0))
    return abs(p["L"] / 2 * math.sin(a)) + abs(p["W"] / 2 * math.cos(a)) + float(v.get("top_y", 0.0))


def build_spec(v, tmp):
    """MjSpec of variant v (convex threads), with its MJCF and meshes written into folder tmp.

    The meshes are read when the spec is compiled, so keep tmp until then.
    Returns (spec, asset params, thread profile).
    """
    p = asset_params(v)
    out_saved = _asset.OUT
    try:
        with patched_params(p):
            _asset.OUT = tmp
            with contextlib.redirect_stdout(io.StringIO()):
                _asset.build()
            shutil.copy(SCENE_XML, os.path.join(tmp, "scene.xml"))
            spec = mujoco.MjSpec.from_file(os.path.join(tmp, "scene.xml"))
            _robot.add_pair_welds(spec)
            pr = _tc.add_convex_threads(spec, radial_clear=float(v.get("thread_radial_clear", 0.0003)),
                                        axial_clear=float(v.get("thread_axial_clear", 0.0002)),
                                        solref=THREAD_SOLREF)
    finally:
        _asset.OUT = out_saved
    spec.option.timestep = DT

    # friction
    mu_t, mu_p = v.get("thread_friction"), v.get("part_friction")
    for g in spec.geoms:
        name = g.name or ""
        if "_thr" in name:
            if mu_t is not None:
                g.friction = [float(mu_t), g.friction[1], g.friction[2]]
        elif name != "floor" and (g.contype or g.conaffinity) and mu_p is not None:
            g.friction = [float(mu_p), g.friction[1], g.friction[2]]

    # top pose on the floor: upside down (quat 0 1 0 0), then yaw about world z
    top = spec.body("top")
    q = np.zeros(4); mujoco.mju_mulQuat(q, quat_z(float(v.get("top_yaw", 0.0))), np.array([0.0, 1, 0, 0]))
    top.quat = q.tolist()
    top.pos = [float(v.get("top_x", 0.0)), float(v.get("top_y", 0.0)), top.pos[2]]

    # legs lie side by side beyond the top's footprint (upstream row starts at y = 0.30)
    y0 = max(0.30, top_footprint_ymax(p, v) + 0.06)
    for k in range(4):
        b = spec.body(f"leg{k}")
        b.pos = [b.pos[0], y0 + 0.065 * k, b.pos[2]]
    _inject_fault(spec, v.get("_fault"))
    return spec, p, pr


def _inject_fault(spec, fault):
    """Deliberate defects for selftest.py: each must be caught by one named check."""
    if not fault:
        return
    if fault == "legs_through_top":          # collider: initial penetration
        for k in range(4):
            b = spec.body(f"leg{k}")
            b.pos = [b.pos[0], -0.15 + 0.065 * k, 0.02]
    elif fault == "missing_thread_piece":    # collider: piece count
        spec.delete(spec.geom("leg2_thr10"))
    elif fault == "extra_joint":             # articulation: joints
        spec.body("socket0").add_joint(name="loose", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    elif fault == "floating_top":            # idle: the top is still falling after the settle time
        spec.body("top").pos = [spec.body("top").pos[0], spec.body("top").pos[1], 1.5]
    else:
        raise ValueError(f"unknown fault {fault}")


def compile_variant(v):
    with tempfile.TemporaryDirectory(prefix="utter_variant_") as tmp:
        spec, p, pr = build_spec(v, tmp)
        m = spec.compile()
    return m, p, pr


def build(v, backend="mujoco"):
    """Model of variant v for a backend. Only MuJoCo CPU exists; Newton waits for W1's fad_sim/assets."""
    if backend == "mujoco":
        return compile_variant(v)
    if backend == "newton":
        raise NotImplementedError("Newton variants need W1's ModelBuilder assets in fad_sim/assets/")
    raise ValueError(backend)
