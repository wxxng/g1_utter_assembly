"""Assembly videos of the furniture assets (MAMMUT and UTTER): every part is carried from the floor to its socket and joined.

  MUJOCO_GL=osmesa python scripts/render_assembly.py --product mammut_stool [--out media/furniture/assembly]

The joining phases are simulated (Newton + SolverMuJoCo on CPU, the couplings of fad_sim.couple.joint, the scripted
hand of fad_sim.couple.drive): push until click, hammer pulses, screwing. Between them the parts are carried along a
scripted path without physics (no robot or hand model yet), and the final turn-over is scripted as well, followed by
a simulated settle on the floor. Long screwing phases are shown sped up (the caption says by how much).
"""
import argparse, math, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import mujoco                                                               # noqa: E402
import numpy as np                                                          # noqa: E402
import warp as wp                                                           # noqa: E402
from PIL import Image, ImageDraw                                            # noqa: E402

import newton                                                               # noqa: E402
from fad_sim.assets.mammut import FLIP, add_mammut, load_mammut             # noqa: E402
from fad_sim.assets.utter import (ensure_mujoco_attributes, load_product, mj_attrs, shape_cfg,   # noqa: E402
                                  socket_local_xforms)
from fad_sim.couple.drive import Drive, tip_pose_for                        # noqa: E402
from fad_sim.couple.joint import Coupling                                   # noqa: E402
from fad_sim.thread.convex import make_solver                               # noqa: E402
from fad_sim.thread.helical import HelicalCoupling, build_utter_helical     # noqa: E402
from render_furniture import COLORS, TITLES                                 # noqa: E402

DT, FPS = 0.001, 30
SCREW_HAND = dict(c_tilt=0.005, k_spin=0.01, tau_max=0.1)
X = lambda r: wp.transform(wp.vec3(*map(float, r[:3])), wp.quat(*map(float, r[3:])))


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


class Scene:
    def __init__(self, product, out, W=800, H=600):
        self.product = product
        self.utter = product.startswith("utter")
        tb = newton.ModelBuilder(); ensure_mujoco_attributes(tb)
        if self.utter:
            self.p = p = load_product(product)
            self.h = h = build_utter_helical(tb, params=p, ground=False)
        else:
            self.p = p = load_mammut(product)
            self.h = h = add_mammut(tb, p)
        main = newton.ModelBuilder(); ensure_mujoco_attributes(main)
        main.add_shape_plane(body=-1, width=6.0, length=6.0, cfg=shape_cfg(main), custom_attributes=mj_attrs())
        main.replicate(tb, world_count=1)
        self.model = model = main.finalize(device="cpu")
        self.s = [model.state(), model.state()]
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.s[0])
        self.solver = make_solver(model, nconmax=4096, njmax=16384)
        if self.utter:
            self.cp = HelicalCoupling(model, self.solver, h, tb.body_count, 1)
        else:
            self.cp = Coupling(model, self.solver, h.coupling, tb.body_count, 1)
        self.ctrl = model.control()
        self.t = 0.0
        self.jch = model.joint_child.numpy()
        self.jqs = model.joint_q_start.numpy()
        self.jds = model.joint_qd_start.numpy()
        # renderer
        self.m = m = self.solver.mj_model
        self.d = mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)                    # world body and plane poses; the rest is set per frame
        labels = list(model.body_label)
        self.mj_body = np.array([labels.index(m.body(i).name) if m.body(i).name in labels else -1 for i in range(m.nbody)])
        for g in range(m.ngeom):
            bname = m.body(m.geom_bodyid[g]).name
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                m.geom_rgba[g] = (0.82, 0.8, 0.76, 1)
            elif "screw" in bname:
                m.geom_rgba[g] = (0.45, 0.45, 0.48, 1)
            else:
                m.geom_rgba[g] = (*COLORS[product], 1)
        m.vis.headlight.ambient[:] = 0.7
        m.vis.headlight.diffuse[:] = 0.4
        m.vis.quality.shadowsize = 0
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        self.r = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = mujoco.MjvCamera()
        if self.utter:
            size = max(p["L"], p["H"])
        else:
            size = max(p.get("top_x", 2 * p.get("top_r", 0.2)), p["H"] + (0.4 if "backrest" in p else 0.0))
        self.cam.lookat[:] = (-0.1, 0.18, 0.12)
        self.cam.distance = 1.6 * size + 0.6
        self.cam.azimuth, self.cam.elevation = 135.0, -25.0
        self.caption = ""
        self.frames = 0
        os.makedirs(out, exist_ok=True)
        self.path = os.path.join(out, f"{product}_assembly.mp4")
        self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                                    "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    # ---------------------------------------------------------------- state access
    def pose(self, b):
        return X(self.s[0].body_q.numpy()[b])

    def set_poses(self, poses):
        s0 = self.s[0]
        jq, jqd = s0.joint_q.numpy(), s0.joint_qd.numpy()
        for b, Xb in poses.items():
            j = int(np.flatnonzero(self.jch == b)[0])
            jq[self.jqs[j]:self.jqs[j] + 7] = [*Xb.p, *Xb.q]
        jqd[:] = 0.0                                    # a carry starts and ends at rest
        s0.joint_q.assign(jq); s0.joint_qd.assign(jqd)
        newton.eval_fk(self.model, s0.joint_q, s0.joint_qd, s0)

    # ---------------------------------------------------------------- rendering
    def frame(self, repeat=1):
        m, d = self.m, self.d
        bq = self.s[0].body_q.numpy()
        for i in range(1, m.nbody):
            b = self.mj_body[i]
            if b >= 0:
                d.xpos[i] = bq[b, :3]
                d.xquat[i] = (bq[b, 6], bq[b, 3], bq[b, 4], bq[b, 5])
                mujoco.mju_quat2Mat(d.xmat[i], d.xquat[i])
        R = d.xmat[m.geom_bodyid].reshape(-1, 3, 3)
        d.geom_xpos[:] = d.xpos[m.geom_bodyid] + np.einsum("gij,gj->gi", R, m.geom_pos)
        gm = np.zeros((m.ngeom, 9))
        for g in range(m.ngeom):
            mujoco.mju_quat2Mat(gm[g], m.geom_quat[g])
        d.geom_xmat[:] = np.einsum("gij,gjk->gik", R, gm.reshape(-1, 3, 3)).reshape(-1, 9)
        self.r.update_scene(d, camera=self.cam, scene_option=self.opt)
        im = Image.fromarray(self.r.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 26], fill=(255, 255, 255))
        dr.text((8, 7), f"{TITLES[self.product]}  |  {self.caption}", fill=(0, 0, 0))
        buf = im.tobytes()
        for _ in range(repeat):
            self.ff.stdin.write(buf)
            self.frames += 1

    def hold(self, seconds):
        self.frame(repeat=int(round(seconds * FPS)))

    # ---------------------------------------------------------------- scripted carry (no physics)
    def carry(self, targets, seconds=1.0, lift=0.12, caption=None, group=None):
        """Move bodies to target poses along a lifted arc. group: {leader: [followers]} moved rigidly with the leader."""
        if caption:
            self.caption = caption
        start = {b: self.pose(b) for b in targets}
        rel = {}
        for lead, fol in (group or {}).items():
            for f in fol:
                rel[f] = (lead, wp.transform_inverse(self.pose(lead)) * self.pose(f))
        n = max(2, int(round(seconds * FPS)))
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s * s - 2 * s * s * s
            poses = {}
            for b, X1 in targets.items():
                X0 = start[b]
                pos = (1 - s) * np.array(X0.p) + s * np.array(X1.p) + np.array([0.0, 0.0, lift * math.sin(math.pi * s)])
                poses[b] = wp.transform(wp.vec3(*pos), wp.quat(*slerp(X0.q, X1.q, s)))
            for f, (lead, Xr) in rel.items():
                poses[f] = poses[lead] * Xr
            self.set_poses(poses)
            self.frame()

    # ---------------------------------------------------------------- simulated phase
    def sim(self, seconds, drive=None, caption=None, speed=1, until=None):
        if caption:
            self.caption = caption if speed == 1 else f"{caption}  (x{speed})"
        every = int(round(speed / (FPS * DT)))
        print(f"[{self.frames / FPS:6.1f} s] sim {seconds} s: {self.caption}", flush=True)
        for i in range(int(round(seconds / DT))):
            s0, s1 = self.s
            s0.body_f.zero_()
            self.cp.update(s0)
            if drive is not None:
                drive.apply(self.model, s0, self.t, DT)
            self.solver.step(s0, s1, self.ctrl, None, DT)
            self.s = [s1, s0]; self.t += DT
            if (i + 1) % every == 0:
                self.frame()
                if until is not None and until():
                    break
        assert np.all(np.isfinite(self.s[0].body_q.numpy())), "simulation diverged"

    def slot(self, name):
        i = self.cp.index[(0, name)]
        st = self.cp.status()
        return int(st["locked"][i]), int(st["engaged"][i]), float(self.cp.slide(self.s[0])[i])

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()
        print(f"{self.path}: {self.frames} frames, {self.frames / FPS:.1f} s", flush=True)


def press(S, male, tip, host, sock_name, force, label, pre=0.06, extra_group=None, pulse=None):
    """Carry one part onto a socket axis, bring it to the mouth, push until it clicks (or to the hand stage)."""
    h = S.h
    Xs = S.pose(host) * h.sock_xforms[sock_name]
    S.carry({male: tip_pose_for(Xs, tip, -pre)}, 0.9, caption=f"{label}: carry to the socket", group=extra_group)
    S.carry({male: tip_pose_for(Xs, tip, -0.002)}, 0.4, lift=0.0, group=extra_group)
    d = Drive(S.model, [male], [tip], [host], [h.sock_xforms[sock_name]], push=5.0)
    S.sim(0.3, d)
    d.set(push=force)
    S.sim(1.0, d, caption=f"{label}: push {force:.0f} N", until=lambda: S.slot(sock_name)[0] == 1)
    if pulse:
        d.set(pulse=pulse)
        S.sim(1.5, d, caption=f"{label}: hammer blows", until=lambda: S.slot(sock_name)[0] == 1)
    lk, en, sl = S.slot(sock_name)
    S.caption = f"{label}: {'clicked' if lk else 'in'} at {1000 * sl:.0f} mm"
    S.sim(0.2)
    return lk


def turn_over(S):
    """Scripted turn-over of the whole assembly (rigid about the top), then a simulated settle on the floor."""
    h, p = S.h, S.p
    parts = list(h.legs) + list(getattr(h, "caps", [])) + list(getattr(h, "screws", []))
    target = wp.transform(wp.vec3(0.0, 0.0, p["H"] + 0.004), wp.quat_identity())
    S.carry({h.top: target}, 2.0, lift=0.25, caption="turn over (scripted)", group={h.top: parts})
    S.sim(1.0, caption="settle on the floor")


def run_utter(product, out):
    """UTTER: the threaded leg ends are screwed into the bosses by the scripted hand (helical thread backend)."""
    S = Scene(product, out)
    h, p = S.h, S.p
    nl = len(h.legs)
    S.caption = "parts"
    S.sim(0.3)
    S.hold(1.0)
    L = p["leg_len"] + p["collar_t"] + p["stub_len"]
    tip = wp.transform(wp.vec3(0.0, 0.0, L), wp.quat_identity())
    sl = socket_local_xforms(p)
    Xt = S.pose(h.top)
    for pre, sec, lift in ((0.08, 1.5, 0.15), (0.0015, 0.5, 0.0)):
        S.carry({h.legs[k]: tip_pose_for(Xt * sl[k], tip, -pre, 0.7 * k) for k in range(nl)}, sec, lift=lift,
                caption="legs onto the bosses")
    d = Drive(S.model, list(h.legs), [tip] * nl, [h.top] * nl, sl, push=2.0, spin=2 * math.pi)
    seat = p["stub_len"]
    S.sim(9.0, d, caption="screw the legs in by hand, 1 rev/s", speed=2, until=lambda: bool(np.all(d.depth.numpy() > seat - 0.0005)))
    depth = d.depth.numpy()
    S.caption = f"seated at {1000 * float(depth.min()):.1f} to {1000 * float(depth.max()):.1f} mm (seat {1000 * seat:.0f} mm)"
    S.sim(0.3, d)
    turn_over(S)
    S.caption = "assembled"
    S.sim(0.5)
    S.hold(2.0)
    S.close()
    if os.environ.get("DEBUG_BODIES"):
        bq = S.s[0].body_q.numpy()
        Xi = wp.transform_inverse(S.pose(h.top))
        for i, lab in enumerate(S.model.body_label):
            r = Xi * X(bq[i])
            print(lab, np.round(bq[i][:3], 4).tolist(), "rel", np.round(list(r.p), 4).tolist(), np.round(list(r.q), 3).tolist())
        print("slide", S.cp.slide(S.s[0]))
    print(product, "depth_mm", np.round(1000 * depth, 2).tolist(), "turns", np.round(d.turns.numpy(), 2).tolist(),
          "top z", round(float(S.pose(h.top).p[2]), 4), flush=True)


def run(product, out):
    if product.startswith("utter"):
        return run_utter(product, out)
    S = Scene(product, out)
    h, p = S.h, S.p
    nl = p["n_legs"]
    S.caption = "parts"
    S.sim(0.3)
    S.hold(1.0)
    results = {}
    if p["joint"] == "press":
        two = p.get("press_force2") is not None
        for k in range(nl):
            results[f"leg{k}"] = press(S, h.legs[k], h.tips["leg"], h.top, h.sockets[k], 1.5 * p["press_force"], f"leg {k + 1}",
                                       pulse=(0.15, 3000.0, 0.003) if two else None)
    else:
        Lb = p["leg_body_len"]
        hx = p.get("top_x", 2 * p.get("top_r", 0.0)) / 2
        z0 = (p["cap"]["stub_len"] if "cap" in p else 0.0) + 0.0005
        stand = [wp.transform(wp.vec3(-hx - 0.25, -0.18 * (nl - 1) / 2 + 0.18 * k, z0), wp.quat_identity()) for k in range(nl)]
        S.carry({h.legs[k]: stand[k] for k in range(nl)}, 1.5, caption="stand the legs up (held)")
        S.carry({h.screws[k]: tip_pose_for(stand[k] * h.sock_xforms[h.leg_sockets[k]], h.tips["screw_lo"], -0.002) for k in range(nl)},
                1.2, caption="screws onto the legs")
        hold = [wp.transform(wp.vec3(*stand[k].p) + wp.vec3(0.0, 0.0, Lb), wp.quat_identity()) for k in range(nl)]
        d = Drive(S.model, h.screws + h.legs, [h.tips["screw_lo"]] * nl + [h.tips["leg"]] * nl, h.legs + [-1] * nl,
                  [h.sock_xforms[n] for n in h.leg_sockets] + hold, push=[2.0] * nl + [0.0] * nl,
                  spin=[2 * math.pi] * nl + [0.0] * nl, hand=SCREW_HAND, update_every=1)
        S.sim(12.0, d, caption="step 1: screw the double-ended screws into the legs, 1 rev/s", speed=4)
        for k in range(nl):
            results[f"screw_leg{k}"] = S.slot(h.leg_sockets[k])
        print("step 1 (locked, engaged tip, slide m):", {k: v for k, v in results.items() if k.startswith("screw_leg")},
              "turns", np.round(d.turns.numpy()[:nl], 2).tolist(), flush=True)
        if os.environ.get("STOP_AFTER_STEP1"):
            S.close(); return
        Xt = S.pose(h.top)
        tips = [wp.transform_inverse(S.pose(h.legs[k])) * S.pose(h.screws[k]) * h.tips["screw_hi"] for k in range(nl)]
        for pre, sec, lift in ((0.08, 1.5, 0.2), (0.002, 0.5, 0.0)):
            S.carry({h.legs[k]: tip_pose_for(Xt * h.sock_xforms[h.sockets[k]], tips[k], -pre) for k in range(nl)}, sec, lift=lift,
                    caption="legs with screws onto the top", group={h.legs[k]: [h.screws[k]] for k in range(nl)})
        d = Drive(S.model, h.legs, tips, [h.top] * nl, [h.sock_xforms[n] for n in h.sockets], push=2.0, spin=2 * math.pi)
        S.sim(12.0, d, caption="step 2: screw the legs into the top, 1 rev/s", speed=4)
        for k in range(nl):
            results[f"screw_top{k}"] = S.slot(h.sockets[k])
    if "cap" in p:
        for k in range(nl):
            results[f"cap{k}"] = press(S, h.caps[k], h.tips["cap"], h.legs[k], h.cap_sockets[k], 1.5 * p["cap"]["press_force"],
                                       f"foot cap {k + 1}")
    turn_over(S)
    if "backrest" in p:
        results["backrest"] = press(S, h.backrest, h.tips["back"], h.top, "back", 1.5 * p["backrest"]["press_force"], "backrest",
                                    pre=0.1)
    S.caption = "assembled"
    S.sim(0.5)
    S.hold(2.0)
    S.close()
    print(product, results, "top z", round(float(S.pose(h.top).p[2]), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default="mammut_stool")
    ap.add_argument("--out", default=os.path.join(ROOT, "media", "furniture", "assembly"))
    a = ap.parse_args()
    run(a.product, a.out)
