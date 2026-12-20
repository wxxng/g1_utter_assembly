"""CPU check for the near-goal reset sampler (fad_sim/gen): legs placed on the helix interleave with the threads.

Runs on the UTTER-only convex-thread model (no G1 meshes needed). For each socket and tip depths 0-21.7 mm,
a leg placed at fad_sim.gen.scene.thread_yaw(depth) must have no thread-thread contact deeper than 0.05 mm,
and the same leg half a turn off the phase must overlap the ridges (> 1 mm), i.e. the phase is not arbitrary.

    python tests/test_reset_helix.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_utter.robot import utter_only_spec
from g1_utter.thread_convex import add_convex_threads
from fad_sim.gen.scene import P, leg_pose_in_socket, quat_from_mat, quat_mul, thread_yaw

spec = utter_only_spec()
add_convex_threads(spec)
m = spec.compile()
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
thread = np.array([bool(m.geom_contype[g] & 8) for g in range(m.ngeom)])
adr = m.jnt_qposadr[m.joint("leg0").id]
top = m.body("top").id
fails = []
worst_on, best_off = 0.0, 0.0
for k in range(4):
    sb = m.body(f"socket{k}").id
    for depth in np.linspace(0.0, P["stub_len"] - 0.0003, 12):
        for off, expect_clear in ((0.0, True), (np.pi, False)):
            sp, sq = d.xpos[sb].copy(), quat_from_mat(d.xmat[sb].reshape(3, 3))
            p, q = leg_pose_in_socket(sp, sq, depth, thread_yaw(depth) + off)
            d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7] = p, q
            mujoco.mj_forward(m, d)
            dmin = min([d.contact[i].dist for i in range(d.ncon)
                        if thread[d.contact[i].geom1] and thread[d.contact[i].geom2]
                        and m.body("leg0").id in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])],
                       default=0.0)
            if expect_clear:
                worst_on = min(worst_on, dmin)
                if dmin < -0.00005:
                    fails.append((k, depth, "on-phase overlap", dmin))
            else:
                best_off = min(best_off, dmin) if depth > 0.003 else best_off
                if depth > 0.003 and dmin > -0.001:
                    fails.append((k, depth, "off-phase clear", dmin))
print(f"on-phase deepest thread contact {1000 * worst_on:.3f} mm; off-phase {1000 * best_off:.3f} mm")
assert not fails, fails[:5]
print("ok")
