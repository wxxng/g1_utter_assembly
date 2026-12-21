"""Push test for two-hand reset states: does the holding hand keep the top in place?

For each state, the friction between the top and the table is lowered (mu = --mu) and a horizontal force of --force N
in a random direction pushes the top for --secs s, robot held at the stored actuator targets. Run twice: as stored
("hold") and with the holding arm moved back to its home pose ("no_hold"). A state passes if the top moves less
than --tol m. Prints counts per phase and condition.

    python scripts/push_test_two_hand.py runs/reset/two_hand --force 4 --out runs/reset/two_hand/push_4N.json
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fad_sim.gen.banks import TWO_HAND_BANKS
from fad_sim.gen.scene import Scene
from fad_sim.gen.two_hand import HOLD, apply_stance

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--force", type=float, default=4.0)
ap.add_argument("--mu", type=float, default=0.1)
ap.add_argument("--secs", type=float, default=1.0)
ap.add_argument("--tol", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--banks", nargs="+", default=list(TWO_HAND_BANKS))
ap.add_argument("--out")
a = ap.parse_args()

sc = Scene()
m, d = sc.m, sc.d
top = m.body("top").id
table = m.body("work_table").id
for g in range(m.ngeom):        # MuJoCo takes the max of the two geoms' friction: lower both sides
    if m.geom_bodyid[g] in (top, table):
        m.geom_friction[g, 0] = a.mu
pel = m.body("pelvis").id
pelvis0 = (m.body_pos[pel].copy(), m.body_quat[pel].copy())
arm_q = m.jnt_qposadr[sc.arm_joints[HOLD]]
arm_act = np.array([np.flatnonzero(sc.act_joint == j)[0] for j in sc.arm_joints[HOLD]])
rng = np.random.default_rng(a.seed)
res = {}
for bank in a.banks:
    f = os.path.join(a.dir, f"{bank}.npz")
    if not os.path.exists(f):
        continue
    z = np.load(f)
    for i in range(len(z["qpos"])):
        meta = json.loads(str(z["meta"][i]))
        apply_stance(m, meta, pelvis0)
        th = rng.uniform(0, 2 * np.pi)
        F = a.force * np.array([np.cos(th), np.sin(th), 0.0])
        for cond in ("hold", "no_hold"):
            q, ctrl = z["qpos"][i].copy(), z["ctrl"][i].copy()
            if cond == "no_hold":
                q[arm_q] = sc.q_home[arm_q]
                ctrl[arm_act] = sc.hold_ctrl(q)[arm_act]
            d.qpos[:], d.qvel[:], d.ctrl[:] = q, 0, ctrl
            d.xfrc_applied[:] = 0
            mujoco.mj_forward(m, d)
            p0 = d.xpos[top].copy()
            d.xfrc_applied[top, :3] = F
            for _ in range(int(a.secs / m.opt.timestep)):
                mujoco.mj_step(m, d)
            dx = float(np.linalg.norm(d.xpos[top][:2] - p0[:2])) if np.isfinite(d.qpos).all() else float("nan")
            res.setdefault(bank, {}).setdefault(cond, []).append(dx)
summary = {}
for bank, r in res.items():
    summary[bank] = {c: dict(passed=int(np.sum(np.array(v) < a.tol)), n=len(v), median_mm=round(1000 * float(np.nanmedian(v)), 1))
                     for c, v in r.items()}
    print(bank, summary[bank])
tot = {c: (sum(s[c]["passed"] for s in summary.values()), sum(s[c]["n"] for s in summary.values())) for c in ("hold", "no_hold")}
print("total", tot)
if a.out:
    json.dump(dict(args=vars(a), summary=summary, total=tot, raw=res), open(a.out, "w"), indent=1)
