"""CPU checks of the generic couplings (fad_sim.couple.joint) on a toy part: a peg into a block.

  python tests/newton/test_couple_cpu.py [--log bench/results/ci_couple.json]

The block (2 kg, on the floor) has one socket on its top face, the peg (0.1 kg) is held on the socket axis by the
scripted hand (fad_sim.couple.drive) and starts 2 mm above the mouth; it is first brought onto the lip with 5 N for
0.3 s. dt 1 ms, coupling update every step, MJWarp on the CPU device.

press (40 N, click, keyed +-10 deg):
  weak_push     20 N for 1.5 s: the peg catches but does not go in (slide < 2 mm)
  push          60 N for 1.5 s: seated and locked
  wrong_key     60 N, peg turned 90 deg: no catch (the parked lip gives way about 1.3 mm)
  pull_out      after the push, -30 N for 1 s: still seated (click)
hammer (10 N to 12 mm, then 400 N):
  hand          30 N for 1.5 s: stops at the stage (10..13 mm)
  blows         30 N + 3000 N blows of 3 ms every 0.15 s: seated and locked within 1.5 s
screw (pitch 3 mm, 18 mm):
  push_only     2 N, no turning, 1 s: the lip blocks the tip (depth < 2 mm; it may catch, but does not advance)
  screw_in      2 N, 1 rev/s, 8 s: seated after about 6 turns
  unscrew       -1 rev/s, pull 1 N, 10 s: released (back at the mouth, coupling off)
"""
import argparse, json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np                                                          # noqa: E402
import warp as wp                                                           # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.utter import ensure_mujoco_attributes, mj_attrs, shape_cfg   # noqa: E402
from fad_sim.assets.parts import add_bore_ring                              # noqa: E402
from fad_sim.couple.drive import Drive, place, tip_pose_for                 # noqa: E402
from fad_sim.couple.joint import LIP_BIT, Coupling, CouplingBuilder, SocketSpec   # noqa: E402
from fad_sim.thread.convex import make_solver                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="")
a = ap.parse_args()
DT = 0.001
R_PEG, R_BORE, BORE_D = 0.010, 0.0105, 0.03
X_SOCK = wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi))  # top face, +z down
TIP = wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())                                          # peg end, +z out


def template(spec_kw):
    tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
    cfg = shape_cfg(tb)
    X_block = wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity())
    block = tb.add_link(xform=X_block, mass=2.0, inertia=wp.mat33(*np.diag([0.002] * 3).flatten()), label="block", lock_inertia=True)
    jf = tb.add_joint_free(block, label="block_free")
    cb = CouplingBuilder(tb)
    js = cb.add_socket(SocketSpec("s", block, X_block, X_SOCK, **spec_kw))
    tb.add_articulation([jf] + js, label="block")
    # block: four boxes around a bore, bore ring of boxes, floor of the bore
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        tb.add_shape_box(block, xform=wp.transform(wp.vec3(sx * 0.0375, sy * 0.0375, 0.0), wp.quat_identity()),
                         hx=0.0125 if sx else 0.05, hy=0.0125 if sy else 0.05, hz=0.02, cfg=cfg, custom_attributes=mj_attrs())
    add_bore_ring(tb, block, X_block_local=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()), r_in=R_BORE, r_out=0.025,
                  depth=BORE_D, axis_down=True, cfg=cfg, attrs=mj_attrs(), label="bore")
    peg = tb.add_body(xform=wp.transform(wp.vec3(0.0, 0.3, 0.2), wp.quat_identity()), mass=0.1,
                      com=wp.vec3(0.0, 0.0, 0.025), inertia=wp.mat33(*np.diag([2e-5, 2e-5, 5e-6]).flatten()), label="peg",
                      lock_inertia=True)
    tb.add_shape_cylinder(peg, xform=wp.transform(wp.vec3(0.0, 0.0, 0.025), wp.quat_identity()), radius=R_PEG, half_height=0.025,
                          cfg=cfg, custom_attributes=mj_attrs(contype=1 | LIP_BIT, conaffinity=1 | LIP_BIT))
    cb.add_tip("s", peg, TIP)
    return tb, block, peg, cb.meta


def batch(spec_kw, yaws):
    tb, block, peg, meta = template(spec_kw)
    nbw = tb.body_count
    main = newton.ModelBuilder(); ensure_mujoco_attributes(main)
    main.add_shape_plane(body=-1, width=3.0, length=3.0, cfg=shape_cfg(main), custom_attributes=mj_attrs())
    main.replicate(tb, world_count=len(yaws))
    model = main.finalize(device="cpu")
    bq = model.body_q.numpy()
    for w, yaw in enumerate(yaws):
        Xb = wp.transform(wp.vec3(*bq[w * nbw + block][:3]), wp.quat(*bq[w * nbw + block][3:]))
        place(model, w * nbw + peg, tip_pose_for(Xb * X_SOCK, TIP, -0.002, yaw))
    s0, s1, ctrl = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver = make_solver(model, nconmax=256, njmax=768)
    cp = Coupling(model, solver, meta, nbw, len(yaws))
    dr = Drive(model, [w * nbw + peg for w in range(len(yaws))], [TIP] * len(yaws), [w * nbw + block for w in range(len(yaws))],
               [X_SOCK] * len(yaws), push=0.0)
    return dict(model=model, solver=solver, s=[s0, s1], ctrl=ctrl, cp=cp, dr=dr, t=0.0, nbw=nbw)


def run(B, seconds):
    m, sol, cp, dr = B["model"], B["solver"], B["cp"], B["dr"]
    for i in range(int(round(seconds / DT))):
        s0, s1 = B["s"]
        cp.update(s0)
        dr.apply(m, s0, B["t"], DT, update=(i % 5 == 0))
        sol.step(s0, s1, B["ctrl"], None, DT)
        B["s"] = [s1, s0]; B["t"] += DT
    d = dr.depth.numpy()
    st = cp.status()
    return dict(depth_mm=(1000 * d).round(2).tolist(), slide_mm=(1000 * cp.slide(B["s"][0])).round(2).tolist(),
                engaged=st["engaged"].tolist(), locked=st["locked"].tolist(), n_catch=st["n_catch"].tolist(),
                turns=dr.turns.numpy().round(2).tolist(), finite=bool(np.all(np.isfinite(d))))


checks = {}
t0 = time.time()
press = dict(kind="press", depth=0.02, press_force=40.0, click=True, key_deg=10.0)
B = batch(press, [0.0, 0.0, math.pi / 2])
B["dr"].set(push=5.0)                     # approach: the tip comes to rest on the lip
run(B, 0.3)
B["dr"].set(push=[20.0, 60.0, 60.0])
r = run(B, 1.5)
checks["weak_push"] = dict(r=r, ok=r["engaged"][0] == 0 and r["slide_mm"][0] < 2.0)
checks["push"] = dict(ok=r["locked"][1] == 1 and r["slide_mm"][1] > 19.4)
checks["wrong_key"] = dict(ok=r["n_catch"][2] == 0 and r["depth_mm"][2] < 3.0)
B["dr"].set(push=-30.0)
r = run(B, 1.0)
checks["pull_out"] = dict(r=r, ok=r["locked"][1] == 1 and r["slide_mm"][1] > 19.4)
print("press", checks["weak_push"]["ok"], checks["push"]["ok"], checks["wrong_key"]["ok"], checks["pull_out"]["ok"], r, flush=True)

hammer = dict(kind="press", depth=0.02, press_force=10.0, press_force2=400.0, stage_depth=0.012, click=True)
B = batch(hammer, [0.0])
B["dr"].set(push=5.0)
run(B, 0.3)
B["dr"].set(push=30.0)
r = run(B, 1.5)
checks["hammer_hand"] = dict(r=r, ok=10.0 < r["slide_mm"][0] < 13.0 and r["locked"][0] == 0)
B["dr"].set(pulse=(0.15, 3000.0, 0.003))
r = run(B, 1.5)
checks["hammer_blows"] = dict(r=r, ok=r["locked"][0] == 1)
print("hammer", checks["hammer_hand"], checks["hammer_blows"], flush=True)

screw = dict(kind="screw", depth=0.018, pitch=0.003)
B = batch(screw, [0.0])
B["dr"].set(push=2.0, spin=0.0)
r = run(B, 1.0)
checks["screw_push_only"] = dict(r=r, ok=r["depth_mm"][0] < 2.0)
B["dr"].set(spin=2 * math.pi)
r = run(B, 8.0)
checks["screw_in"] = dict(r=r, ok=r["slide_mm"][0] > 17.9 and r["n_catch"][0] == 1)
B["dr"].set(spin=-2 * math.pi, push=-1.0)     # the socket points down: pull against gravity
r = run(B, 10.0)
checks["unscrew"] = dict(r=r, ok=r["engaged"][0] == -1 and r["depth_mm"][0] < 1.5)
print("screw", checks["screw_push_only"], checks["screw_in"], checks["unscrew"], flush=True)

ok = all(c["ok"] for c in checks.values())
out = dict(checks=checks, ok=ok, wall_s=round(time.time() - t0, 1))
if a.log:
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    json.dump(out, open(a.log, "w"), indent=1)
print(json.dumps({k: v["ok"] for k, v in checks.items()}), "ok", ok)
sys.exit(0 if ok else 1)
