"""real2sim checks, MuJoCo CPU. Run from the repository root:

  python -m pytest real2sim/tests -q            # all, about 1 min on 4 cores
  python -m pytest real2sim/tests -q -m "not slow"
"""
import json
import math
import os
import shutil

import numpy as np
import pytest

from real2sim import features as F
from real2sim import fit as FIT
from real2sim import rig as R
from real2sim import schema, synth

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(os.path.dirname(HERE), "templates")


def test_rig_uses_the_repo_thread():
    """Same piece counts as add_convex_threads on the full model (README: 77 per leg, 85 per socket)."""
    from g1_utter.robot import utter_only_spec
    from g1_utter.thread_convex import add_convex_threads
    spec = utter_only_spec(); add_convex_threads(spec)
    m = spec.compile()
    names = [m.geom(i).name for i in range(m.ngeom)]
    rig = R.build()
    assert rig.n_male == sum(n.startswith("leg0_thr") for n in names) == 77
    assert rig.n_female == sum(n.startswith("sock0_thr") for n in names) == 85
    # module parameters are restored after a build with other ones
    from g1_utter import thread_convex as tc
    R.build({"pitch": 0.005})
    assert tc.PITCH == tc.P["pitch"] == 0.0045


def test_torque_angle_seats_and_advances_one_pitch_per_turn():
    rig = R.build()
    r = R.torque_angle(rig, start_deg=135, axial_load=5.0, speed_rps=1.0)
    assert r.seated
    sel = (r.depth > 0.004) & (r.depth < 0.018)
    rate = np.polyfit(r.angle[sel] / (2 * math.pi), r.depth[sel], 1)[0]
    assert abs(rate - rig.params["pitch"]) < 0.05 * rig.params["pitch"]
    # start angle moves the seat by the same angle (s deg further back = s/360 more turns)
    r2 = R.torque_angle(rig, start_deg=225, axial_load=5.0, speed_rps=1.0)
    assert abs((r2.seat_angle - r.seat_angle) / (2 * math.pi) - 0.25) < 0.05


def test_features_find_the_seat_from_torque_alone():
    rig = R.build()
    r = R.torque_angle(rig, start_deg=135, axial_load=15.0, speed_rps=1.0)
    f = F.torque_angle_features(r.angle, r.torque)
    # depth seat (tip 0.5 mm short of full) comes a little before the collar torque rise
    assert f.seated and 0 <= f.turns_to_seat - r.seat_angle / (2 * math.pi) < 0.25
    assert 0 < f.running < 0.5


def test_templates_load(tmp_path):
    d = tmp_path / "s"
    shutil.copytree(TEMPLATES, d)
    meta, dims, runs = schema.load_session(str(d))
    assert meta["table_set_id"]
    assert {r.kind for r in runs} == {"torque_angle", "spin"}
    stats = schema.dimension_stats(dims)
    geom, prior = schema.dims_to_params(stats, R.base_params())
    assert abs(geom["pitch"] - 0.0045) < 2e-4


def test_calipers_recover_geometry(tmp_path):
    truth = {"radial_clear": 0.00025, "pitch": 0.0046}
    out = synth.make(str(tmp_path / "s"), truth, plan=dict(synth.PLAN_QUICK, starts=[135], loads=[5.0], spin_torques=[]))
    _, dims, _ = schema.load_session(out)
    geom, prior = schema.dims_to_params(schema.dimension_stats(dims), R.base_params())
    assert abs(geom["pitch"] - 0.0046) < 2e-5
    assert abs(prior["radial_clear"][0] - 0.00025) < 3e-5
    p = R.base_params(truth)
    assert abs(geom["sock_r"] - p["sock_r"]) < 3e-5 and abs(geom["stub_r"] - p["stub_r"]) < 3e-5


@pytest.mark.slow
def test_fit_recovers_known_parameters(tmp_path):
    """Synthetic session from known parameters (+ sensor noise): the grid search must land on them."""
    truth = {"thread_friction": 0.45, "radial_clear": 0.00025, "frictionloss": 0.02, "solref_tc": 0.0025}
    session = synth.make(str(tmp_path / "synth"), truth, seed=1)
    grid = json.load(open(os.path.join(os.path.dirname(HERE), "grid.json")))
    grid.update(thread_friction=[0.3, 0.45, 0.6], radial_clear=[0.0002, 0.00025, 0.0003],
                solref_tc=[0.0025], frictionloss=[0.0, 0.02])
    gpath = tmp_path / "grid.json"; gpath.write_text(json.dumps(grid))
    out = tmp_path / "out"
    s = FIT.fit(session, str(gpath), str(out), jobs=os.cpu_count(), rounds_csv=str(tmp_path / "rounds.csv"), verbose=False)
    assert s["best"]["theta"] == truth
    for name in ("fit.json", "candidate_params.json", "randomization.json", "pairs.csv", "report.md"):
        assert (out / name).exists()
    rand = json.load(open(out / "randomization.json"))["params"]
    for k, v in truth.items():
        assert rand[k]["low"] <= v <= rand[k]["high"]
    assert "0.0 pp" in (out / "report.md").read_text()
    assert len((tmp_path / "rounds.csv").read_text().splitlines()) == 2
