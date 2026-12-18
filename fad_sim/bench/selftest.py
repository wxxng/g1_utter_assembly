"""Fast checks of the measurement code itself (CPU CI). Exits 1 on the first failure.

  python -m fad_sim.bench.selftest              # MuJoCo CPU backend
  python -m fad_sim.bench.selftest --mjwarp     # also the MjWarp backend on Warp's CPU device (slow first compile)
"""
import argparse
import math
import sys

import mujoco
import numpy as np

from . import backend as B
from . import chain as C
from . import gates as G
from . import scene as S

TOY = """
<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 {z}"><freejoint/><geom name="boxg" type="box" size="0.05 0.05 0.05" mass="1"/></body>
    <body name="ball" pos="0.5 0 0.3"><freejoint/><geom name="ballg" type="sphere" size="0.02" mass="0.1"/></body>
  </worldbody>
</mujoco>
"""


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        sys.exit(1)


def penetration(kind, device=None):
    """A box placed 1 mm into the floor: the first step must see a contact at about -1 mm."""
    m = mujoco.MjModel.from_xml_string(TOY.format(z=0.05 - 0.001))
    mask = np.zeros(m.ngeom, bool); mask[m.geom("boxg").id] = True
    be = B.make(kind, m, 2, mask, device, nconmax=64, njmax=128)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    be.reset(np.repeat(d.qpos[None], 2, 0))
    be.step(1)
    cs = be.contact_stats()
    check(np.allclose(cs["min_dist"], -0.001, atol=2e-4), f"{kind}: penetration of a box 1 mm into the floor = {cs['min_dist']}")
    check(np.allclose(cs["min_dist_mask"], cs["min_dist"]), f"{kind}: masked contacts include the box")
    check((cs["ncon_max"] >= 1).all() and (cs["overflow_steps"] == 0).all(), f"{kind}: contact count {cs['ncon_max']}, no overflow")
    cs2 = be.contact_stats()
    check(np.isinf(cs2["min_dist"]).all(), f"{kind}: stats cleared after read")
    # the ball falls 0.3 m: drift must be seen, the box (resting) barely moves
    fb = np.array([m.body("box").id, m.body("ball").id])
    p0 = be.get("xpos")[:, fb]
    be.step(300)
    dz = np.linalg.norm(be.get("xpos")[:, fb] - p0, axis=-1)
    check((dz[:, 1] > 0.2).all() and (dz[:, 0] < 0.002).all(), f"{kind}: falling ball drifts {dz[0, 1]:.3f} m, resting box {1000 * dz[0, 0]:.3f} mm")
    # per-world model override
    fr = np.repeat(m.geom_friction[None], 2, 0); fr[1, :, 0] = 0.05
    be.set_model("geom_friction", fr)
    be.reset(np.repeat(d.qpos[None], 2, 0))
    xfrc = np.zeros((2, m.nbody, 6)); xfrc[:, m.body("box").id, 0] = 3.0     # 3 N sideways on a 1 kg box
    be.set("xfrc_applied", xfrc); be.step(200)
    x = be.get("xpos")[:, m.body("box").id, 0]
    check(x[1] - x[0] > 0.01, f"{kind}: per-world friction (world 1: mu 0.05) slides further: {x}")


def unit():
    q = np.array([[1, 0, 0, 0.0]]); r = B.yaw_quat(np.array([math.pi / 2]))
    check(abs(B.quat_angle(q, r)[0] - math.pi / 2) < 1e-9, "quat_angle of a 90 deg yaw")
    s = C.slerp(q, r, np.array([0.5]))
    check(abs(np.linalg.norm(s) - 1) < 1e-9 and abs(B.quat_angle(q, s)[0] - math.pi / 4) < 1e-9, "slerp halfway is 45 deg, unit norm")
    check(C.smooth(np.array([0.0]))[0] == 0 and C.smooth(np.array([1.0]))[0] == 1, "smoothstep endpoints")
    check(abs(S.torque_push_law(np.array([0.0]))[0] - min(0.12 + 0.004 * 2 * math.pi, 0.3)) < 1e-12, "torque law = tests/test_convex_thread.py")
    doc = G.load()
    check(not G.check(doc), "gates.yaml schema")
    j = G.judge(doc, {"G4": {"max_penetration_mm": 0.3}, "G5": {"max_body_drift_mm": 0.1}})
    check(j["G4"] is None and j["G5"] is True, "judge: G4 has no bound yet, G5 passes at 0.1 mm")


def geometry():
    m = S.build(); ids = S.Ids(m)
    be = B.MujocoCpu(m, 2)
    Q, pairs, _ = S.screw_start(m, 2)
    be.reset(Q)
    st = S.read(be)
    dep = S.depth(st, ids, pairs[:, 0], pairs[:, 1])
    check(np.allclose(dep, -S.MOUTH_GAP, atol=1e-6), f"start depth is {-1000 * S.MOUTH_GAP} mm: {1000 * dep}")
    check((S.off_axis(st, ids, pairs[:, 0], pairs[:, 1]) < 1e-6).all(), "start tip on the socket axis")
    mh = S.build(hand=True)
    check(S.Ids(mh).hand_eq is not None and mh.nmocap == 1, "hand model: 1 mocap body, 4 hand welds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjwarp", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    unit(); geometry(); penetration("cpu")
    if a.mjwarp:
        penetration("mjwarp", a.device)
    print("selftest passed")


if __name__ == "__main__":
    main()
