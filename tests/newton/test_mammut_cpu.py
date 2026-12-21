"""CPU checks of the MAMMUT assets (fad_sim.assets.mammut) with the generic couplings (fad_sim.couple.joint).

  python tests/newton/test_mammut_cpu.py --product mammut_stool|mammut_chair|mammut_table|mammut_table_round [--log ...]

dt 1 ms, coupling update every step, MJWarp on the CPU device, scripted hand (fad_sim.couple.drive). A part is first
brought onto the lip of its socket with 5 N for 0.3 s ("approach"). Checks, where the product has the joint:
  assembled  all parts seated by seat_parts, the piece stood on the floor, 1 s: surface height within 1 cm of H
  load       then 343 N (35 kg, the IKEA max load of the stool) on the seat / top for 1 s: every coupling still
             engaged, sag < 5 mm, no part > 2 mm from its seated pose
  insert     (press legs) one world per leg socket, seat upside down: push 1.5 x press_force for 1.5 s -> clicked
  weak_push  (press legs) 0.5 x press_force for 1.5 s -> not seated
  hammer     (two-stage legs) 1.5 x press_force stops at the stage (within -1..+3 mm), then 3000 N blows of 3 ms every 0.15 s -> clicked
  caps       assembled piece upside down, a cap pushed onto every foot with 1.5 x its press_force for 1 s -> clicked
  backrest   assembled chair upright, backrest pushed into the slots with 1.5 x press_force for 1.5 s -> clicked
  screw_leg  (screw) leg held upright on the floor, screw turned in at 1 rev/s with 2 N for 12 s -> seated
  screw_top  (screw) top upside down, leg with its screw turned into the top at 1 rev/s with 2 N for 13 s -> seated
"""
import argparse, json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np                                                          # noqa: E402
import warp as wp                                                           # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.mammut import FLIP, add_mammut, load_mammut             # noqa: E402
from fad_sim.assets.utter import ensure_mujoco_attributes, mj_attrs, shape_cfg   # noqa: E402
from fad_sim.couple.drive import Drive, place, tip_pose_for                 # noqa: E402
from fad_sim.couple.joint import Coupling, seat_parts                       # noqa: E402
from fad_sim.thread.convex import make_solver                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--product", default="mammut_stool")
ap.add_argument("--only", default="", help="comma-separated check names")
ap.add_argument("--log", default="")
a = ap.parse_args()
DT = 0.001
p = load_mammut(a.product)
X = lambda r: wp.transform(wp.vec3(*map(float, r[:3])), wp.quat(*map(float, r[3:])))
want = lambda name: not a.only or name in a.only.split(",")
UP = wp.transform(wp.vec3(0.0, 0.0, p["H"] + 0.002), wp.quat_identity())
DOWN = wp.transform(wp.vec3(0.0, 0.0, 0.0005), FLIP)
# a light part (the screw: 25 g, inertia floor 1e-5 kg m^2): softer tilt damping, a speed loop updated every step
SCREW_HAND = dict(c_tilt=0.005, k_spin=0.01, tau_max=0.1)


def world(nworld, top_xform=None):
    tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
    h = add_mammut(tb, p, top_xform=top_xform)
    nbw = tb.body_count
    main = newton.ModelBuilder(); ensure_mujoco_attributes(main)
    main.add_shape_plane(body=-1, width=6.0, length=6.0, cfg=shape_cfg(main), custom_attributes=mj_attrs())
    main.replicate(tb, world_count=nworld)
    model = main.finalize(device="cpu")
    st = [model.state(), model.state()]
    newton.eval_fk(model, model.joint_q, model.joint_qd, st[0])
    solver = make_solver(model, nconmax=1024, njmax=6144)
    cp = Coupling(model, solver, h.coupling, nbw, nworld)
    return dict(model=model, solver=solver, s=st, ctrl=model.control(), cp=cp, h=h, nbw=nbw, t=0.0, drive=None, extra=None)


def sync(B):
    B["s"][0].joint_q.assign(B["model"].joint_q)
    newton.eval_fk(B["model"], B["model"].joint_q, B["model"].joint_qd, B["s"][0])


def run(B, seconds):
    m, sol, cp = B["model"], B["solver"], B["cp"]
    for i in range(int(round(seconds / DT))):
        s0, s1 = B["s"]
        s0.body_f.zero_()
        cp.update(s0)
        if B["drive"] is not None:
            B["drive"].apply(m, s0, B["t"], DT)
        if B["extra"] is not None:
            B["extra"](s0)
        sol.step(s0, s1, B["ctrl"], None, DT)
        B["s"] = [s1, s0]; B["t"] += DT


def slot_state(B, pairs):
    """(locked, slide mm, engaged) for (world, socket name) pairs."""
    st = B["cp"].status()
    sl = B["cp"].slide(B["s"][0])
    idx = [B["cp"].index[wn] for wn in pairs]
    return ([int(st["locked"][i]) for i in idx], [round(1000 * float(sl[i]), 2) for i in idx],
            [int(st["engaged"][i]) for i in idx])


def depth_of(B, name):
    spec = next(s for s in B["cp"].meta.sockets if s.name == name)
    return spec.depth


checks = {}
t0 = time.time()
nl = p["n_legs"]
press_legs = p["joint"] == "press"

# assembled + load
if want("assembled") or want("load"):
    B = world(1, top_xform=UP)
    h = B["h"]
    seat_parts(B["model"], B["s"][0], B["cp"], h.assembled_seats(0))
    run(B, 1.0)
    q = B["s"][0].body_q.numpy()
    z0 = float(q[h.top][2])
    up = float(wp.quat_rotate(X(q[h.top]).q, wp.vec3(0.0, 0.0, 1.0))[2])
    checks["assembled"] = dict(top_z_m=round(z0, 4), H=p["H"], top_up=round(up, 4),
                               ok=bool(abs(z0 - p["H"]) < 0.01 and up > 0.999))
    print("assembled", checks["assembled"], flush=True)
    rel0 = {b: wp.transform_inverse(X(q[h.top])) * X(q[b]) for b in h.legs + h.caps + h.screws + ([h.backrest] if h.backrest >= 0 else [])}
    top = h.top

    def load(s):
        f = s.body_f.numpy(); f[top, 2] -= 343.0; s.body_f.assign(f)

    B["extra"] = load
    run(B, 1.0)
    q = B["s"][0].body_q.numpy()
    z1 = float(q[h.top][2])
    st = B["cp"].status()
    off = max(float(np.linalg.norm(np.array((wp.transform_inverse(X(q[h.top])) * X(q[b])).p) - np.array(r.p))) for b, r in rel0.items())
    checks["load"] = dict(sag_mm=round(1000 * (z0 - z1), 2), engaged=st["engaged"].tolist(), locked=st["locked"].tolist(),
                          max_part_offset_mm=round(1000 * off, 2), finite=bool(np.all(np.isfinite(q))),
                          ok=bool(np.all(st["engaged"] >= 0) and z0 - z1 < 0.005 and off < 0.002))
    print("load", checks["load"], flush=True)

# press legs: insert, weak push, hammer
if press_legs and (want("insert") or want("hammer")):
    two_stage = p.get("press_force2") is not None
    n = nl + (0 if two_stage else 1)
    B = world(n, top_xform=DOWN)
    h, nbw, m = B["h"], B["nbw"], B["model"]
    bq = B["s"][0].body_q.numpy()
    males, tips, hosts, socks = [], [], [], []
    for w in range(n):
        k = w if w < nl else 0
        place(m, w * nbw + h.legs[k], tip_pose_for(X(bq[w * nbw + h.top]) * h.sock_xforms[h.sockets[k]], h.tips["leg"], -0.002, 0.0))
        males.append(w * nbw + h.legs[k]); tips.append(h.tips["leg"]); hosts.append(w * nbw + h.top)
        socks.append(h.sock_xforms[h.sockets[k]])
    sync(B)
    B["drive"] = Drive(m, males, tips, hosts, socks, push=5.0)
    run(B, 0.3)
    F = p["press_force"]
    pairs = [(w, h.sockets[w if w < nl else 0]) for w in range(n)]
    B["drive"].set(push=[1.5 * F] * nl + [0.5 * F] * (n - nl))
    run(B, 1.5)
    lk, sl, _ = slot_state(B, pairs)
    if two_stage:
        stage = 1000 * p["stage_depth"]
        checks["hammer_hand"] = dict(locked=lk, slide_mm=sl, stage_mm=stage,
                                     ok=bool(not any(lk) and all(stage - 1.0 < s < stage + 3.0 for s in sl)))
        B["drive"].set(pulse=(0.15, 3000.0, 0.003))
        run(B, 1.5)
        lk, sl, _ = slot_state(B, pairs)
        checks["hammer"] = dict(locked=lk, slide_mm=sl, ok=bool(all(lk)))
        print("hammer", checks["hammer_hand"], checks["hammer"], flush=True)
    else:
        checks["insert"] = dict(locked=lk[:nl], slide_mm=sl[:nl], ok=bool(all(lk[:nl])))
        checks["weak_push"] = dict(locked=lk[nl], slide_mm=sl[nl], ok=bool(lk[nl] == 0 and sl[nl] < 3.0))
        print("insert", checks["insert"], "weak", checks["weak_push"], flush=True)

# caps: assembled upside down, one cap per foot
if "cap" in p and want("caps"):
    B = world(1, top_xform=DOWN)
    h, m = B["h"], B["model"]
    seat_parts(m, B["s"][0], B["cp"], h.assembled_seats(0, caps=False, backrest=False))
    bq = B["s"][0].body_q.numpy()
    for k in range(nl):
        place(m, h.caps[k], tip_pose_for(X(bq[h.legs[k]]) * h.sock_xforms[h.cap_sockets[k]], h.tips["cap"], -0.002, 0.0))
    jq = B["s"][0].joint_q.numpy()
    mq = m.joint_q.numpy()
    for k in range(nl):     # take the cap poses from model.joint_q, the rest from the seated state
        jnt = int(np.flatnonzero(m.joint_child.numpy() == h.caps[k])[0]); s0 = m.joint_q_start.numpy()[jnt]
        jq[s0:s0 + 7] = mq[s0:s0 + 7]
    B["s"][0].joint_q.assign(jq); m.joint_q.assign(jq)
    newton.eval_fk(m, m.joint_q, m.joint_qd, B["s"][0])
    B["drive"] = Drive(m, h.caps, [h.tips["cap"]] * nl, h.legs, [h.sock_xforms[n] for n in h.cap_sockets], push=5.0)
    run(B, 0.3)
    B["drive"].set(push=1.5 * p["cap"]["press_force"])
    run(B, 1.0)
    lk, sl, _ = slot_state(B, [(0, n) for n in h.cap_sockets])
    checks["caps"] = dict(locked=lk, slide_mm=sl, ok=bool(all(lk)))
    print("caps", checks["caps"], flush=True)

# backrest
if "backrest" in p and want("backrest"):
    B = world(1, top_xform=UP)
    h, m = B["h"], B["model"]
    seat_parts(m, B["s"][0], B["cp"], h.assembled_seats(0, backrest=False))
    bq = B["s"][0].body_q.numpy()
    jq = B["s"][0].joint_q.numpy()
    Xb = tip_pose_for(X(bq[h.top]) * h.sock_xforms["back"], h.tips["back"], -0.002, 0.0)
    jnt = int(np.flatnonzero(m.joint_child.numpy() == h.backrest)[0]); s0 = m.joint_q_start.numpy()[jnt]
    jq[s0:s0 + 7] = [*Xb.p, *Xb.q]
    B["s"][0].joint_q.assign(jq); m.joint_q.assign(jq)
    newton.eval_fk(m, m.joint_q, m.joint_qd, B["s"][0])
    B["drive"] = Drive(m, [h.backrest], [h.tips["back"]], [h.top], [h.sock_xforms["back"]], push=5.0)
    run(B, 0.3)
    B["drive"].set(push=1.5 * p["backrest"]["press_force"])
    run(B, 1.5)
    lk, sl, _ = slot_state(B, [(0, "back")])
    checks["backrest"] = dict(locked=lk, slide_mm=sl, ok=bool(all(lk)))
    print("backrest", checks["backrest"], flush=True)

# screw: stage 1 (screw into a leg held upright), stage 2 (leg + screw into the top)
if p["joint"] == "screw" and want("screw_leg"):
    B = world(1, top_xform=DOWN)
    h, m = B["h"], B["model"]
    Lb = p["leg_body_len"]
    leg_pose = wp.transform(wp.vec3(0.6, 0.0, p["cap"]["stub_len"] + 0.0005 if "cap" in p else 0.0005), wp.quat_identity())
    place(m, h.legs[0], leg_pose)
    place(m, h.screws[0], tip_pose_for(leg_pose * h.sock_xforms[h.leg_sockets[0]], h.tips["screw_lo"], -0.002, 0.0))
    sync(B)
    hold = wp.transform(wp.vec3(*leg_pose.p) + wp.vec3(0.0, 0.0, Lb), wp.quat_identity())
    B["drive"] = Drive(m, [h.screws[0], h.legs[0]], [h.tips["screw_lo"], h.tips["leg"]], [h.legs[0], -1],
                       [h.sock_xforms[h.leg_sockets[0]], hold], push=[2.0, 0.0], spin=[2 * math.pi, 0.0],
                       hand=SCREW_HAND, update_every=1)
    run(B, 12.0)
    lk, sl, en = slot_state(B, [(0, h.leg_sockets[0])])
    d = 1000 * depth_of(B, h.leg_sockets[0])
    checks["screw_leg"] = dict(slide_mm=sl, seat_mm=d, engaged=en, turns=round(float(B["drive"].turns.numpy()[0]), 2),
                               ok=bool(en[0] >= 0 and sl[0] > d - 0.3))
    print("screw_leg", checks["screw_leg"], flush=True)

if p["joint"] == "screw" and want("screw_top"):
    B = world(1, top_xform=DOWN)
    h, m = B["h"], B["model"]
    bq = B["s"][0].body_q.numpy()
    place(m, h.screws[0], tip_pose_for(X(bq[h.top]) * h.sock_xforms[h.sockets[0]], h.tips["screw_hi"], -0.002, 0.0))
    sync(B)
    seat_parts(m, B["s"][0], B["cp"], [(0, h.leg_sockets[0], 0, "host")])
    q = B["s"][0].body_q.numpy()
    tip_on_leg = wp.transform_inverse(X(q[h.legs[0]])) * X(q[h.screws[0]]) * h.tips["screw_hi"]
    B["drive"] = Drive(m, [h.legs[0]], [tip_on_leg], [h.top], [h.sock_xforms[h.sockets[0]]], push=2.0, spin=2 * math.pi)
    run(B, 13.0)
    lk, sl, en = slot_state(B, [(0, h.sockets[0]), (0, h.leg_sockets[0])])
    d = 1000 * depth_of(B, h.sockets[0])
    checks["screw_top"] = dict(slide_mm=sl, seat_mm=d, engaged=en, turns=round(float(B["drive"].turns.numpy()[0]), 2),
                               ok=bool(en[0] >= 0 and en[1] >= 0 and sl[0] > d - 0.3 and sl[1] > 1000 * depth_of(B, h.leg_sockets[0]) - 0.3))
    print("screw_top", checks["screw_top"], flush=True)

ok = all(c["ok"] for c in checks.values())
out = dict(product=a.product, checks=checks, ok=ok, wall_s=round(time.time() - t0, 1))
if a.log:
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    json.dump(out, open(a.log, "w"), indent=1)
print(json.dumps({k: v["ok"] for k, v in checks.items()}), "ok", ok)
sys.exit(0 if ok else 1)
