"""G1 on CPU: start-angle sweep (4 sockets x 36 yaws = 144 cases) on the MJCF reference and on the
Newton-built model compiled by SolverMuJoCo, both stepped with MuJoCo CPU (float64, one case per process).

Case c: socket k = c % 4, leg j = (k + 1) % 4, start yaw = 10 deg * (c // 4) + offset. Seat test as in
tests/test_convex_thread.py (seated when the tip is within 1.5 mm of the seat). Two drives:
  torque : the README test, push 2 N and torque tau = clip(0.12 + 0.004 (2 pi - spin)) on a free leg
  hand   : the G1 gate, a hand that holds the leg axis on the socket axis and turns it at 1 rev/s
           (fad_sim.thread.screw.HAND), push 2 N

  python tests/newton/sweep_start_angles.py --model both --procs 4 --log bench/results/g1_cpu_sweep.json
  python tests/newton/sweep_start_angles.py --model ref --ctrl hand --offsets 0,2.5,5,7.5 --seconds 10
The GPU gate G1 runs the same cases batched on MJWarp through Newton: python -m fad_sim.thread.gates g1
"""
import argparse, json, math, multiprocessing as mp, os, sys, time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

_M = {}


def models(which):
    import mujoco
    if which in _M:
        return _M[which]
    if which == "ref":
        from g1_utter.robot import utter_only_spec
        from g1_utter.thread_convex import add_convex_threads
        spec = utter_only_spec(); add_convex_threads(spec); spec.option.timestep = 0.001
        m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        frame = lambda d, k: (d.xpos[m.body(f"socket{k}").id], d.xmat[m.body(f"socket{k}").id].reshape(3, 3))
        tip = lambda j: m.site(f"leg{j}_tip").id
    else:
        from fad_sim.thread.convex import DT, build_utter_convex, make_solver
        b, h, _ = build_utter_convex()
        solver = make_solver(b.finalize(device="cpu"), cpu=True)
        m = solver.mj_model; m.opt.timestep = DT
        d = mujoco.MjData(m); d.qpos[:] = solver.mj_data.qpos; mujoco.mj_forward(m, d)
        sid = lambda name: next(i for i in range(m.nsite) if m.site(i).name.rsplit("_", 1)[0] == name)
        S = {k: sid(f"socket{k}") for k in range(4)}; TIP = {j: sid(f"leg{j}_tip") for j in range(4)}
        frame = lambda d, k: (d.site_xpos[S[k]], d.site_xmat[S[k]].reshape(3, 3))
        tip = lambda j: TIP[j]
    _M[which] = (m, d.qpos.copy(), frame, tip)
    return _M[which]


def run_case(args):
    import mujoco
    which, c, seconds, ctrl, off, early = args
    from fad_sim.assets.utter import load_params
    from fad_sim.thread.screw import HAND
    P = load_params()
    m, q0, frame, tip = models(which)
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    k, j, yaw = c % 4, (c % 4 + 1) % 4, math.radians(10.0 * (c // 4) + off)
    l = m.body(f"leg{j}").id; adr = m.jnt_qposadr[m.body_jntadr[l]]
    ps, Rs = (x.copy() for x in frame(d, k))
    qs = np.zeros(4); mujoco.mju_mat2Quat(qs, Rs.flatten())
    ql = np.zeros(4); mujoco.mju_mulQuat(ql, qs, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
    d.qpos[adr:adr + 3] = ps + Rs[:, 2] * (-0.0015 - (P["leg_len"] + P["collar_t"] + P["stub_len"]))
    d.qpos[adr + 3:adr + 7] = ql
    mujoco.mj_forward(m, d)
    tau = spin = 0.0; t_seat = None; ti = tip(j); depth = 0.0
    for i in range(int(seconds / m.opt.timestep)):
        ps, Rs = frame(d, k); zs = Rs[:, 2]
        if i % 5 == 0:
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, l, v, 0)
            spin = v[:3] @ zs
            if ctrl == "torque":
                tau = float(np.clip(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3))
            else:
                tau = float(np.clip(HAND["k_spin"] * (HAND["spin"] - spin), -HAND["tau_max"], HAND["tau_max"]))
        f = np.r_[2 * zs, tau * zs]
        if ctrl == "hand":              # PD on the leg tilt and on the lateral offset of its COM from the socket axis
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, l, v, 0)
            w, vl = v[:3], v[3:]
            zl = d.xmat[l].reshape(3, 3)[:, 2]
            f[3:] += HAND["k_tilt"] * np.cross(zl, zs) - HAND["c_tilt"] * (w - (w @ zs) * zs)
            r = d.xipos[l] - ps
            f[:3] += -HAND["k_lat"] * (r - (r @ zs) * zs) - HAND["c_lat"] * (vl - (vl @ zs) * zs)
        d.xfrc_applied[l] = f
        mujoco.mj_step(m, d)
        if i % 10 == 9:
            depth = float((d.site_xpos[ti] - frame(d, k)[0]) @ frame(d, k)[1][:, 2])
            if not np.isfinite(depth):
                break
            if depth > P["stub_len"] - 0.0015:
                t_seat = t_seat if t_seat is not None else d.time
                if early and d.time - t_seat >= 0.2:
                    break                       # seated and stayed seated for 0.2 s
            else:
                t_seat = None
    return dict(model=which, case=c, offset_deg=off, socket=k, leg=j, yaw_deg=10.0 * (c // 4) + off, final_depth_mm=1000 * depth,
                seated=bool(depth > P["stub_len"] - 0.0015), t_seat=t_seat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="both", choices=["ref", "newton", "both"])
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--cases", type=int, default=144)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--ctrl", default="torque", choices=["torque", "hand"])
    ap.add_argument("--offsets", default="0", help="start-yaw offsets [deg], comma separated; each adds 144 cases")
    ap.add_argument("--early-stop", action="store_true", help="end a case once it stayed seated for 0.2 s")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    which = ["ref", "newton"] if a.model == "both" else [a.model]
    offs = [float(x) for x in a.offsets.split(",")]
    jobs = [(w, c, a.seconds, a.ctrl, o, a.early_stop) for w in which for o in offs for c in range(a.cases)]
    t0 = time.time(); out = []
    with mp.get_context("fork").Pool(a.procs) as pool:
        for r in pool.imap_unordered(run_case, jobs):
            out.append(r)
            if len(out) % 24 == 0:
                print(f"{len(out)}/{len(jobs)} done ({time.time() - t0:.0f} s)", flush=True)
    summary = dict(ctrl=a.ctrl, offsets_deg=offs)
    for w in which:
        rs = sorted([r for r in out if r["model"] == w], key=lambda r: (r["offset_deg"], r["case"]))
        ok = [r for r in rs if r["seated"]]
        ts = [r["t_seat"] for r in ok if r["t_seat"] is not None]
        per = {str(o): sum(r["seated"] for r in rs if r["offset_deg"] == o) for o in offs}
        summary[w] = dict(seated=len(ok), cases=len(rs), seated_per_offset=per, seated_min_offset=min(per.values()),
                          not_seated=[(r["socket"], r["yaw_deg"], round(r["final_depth_mm"], 2)) for r in rs if not r["seated"]],
                          t_seat_median_s=float(np.median(ts)) if ts else None, t_seat_max_s=float(max(ts)) if ts else None)
        print(f"{w}: seated {len(ok)}/{len(rs)} per offset {per}  t_seat median {summary[w]['t_seat_median_s']} max {summary[w]['t_seat_max_s']}  not seated {summary[w]['not_seated']}")
    if len(which) == 2:
        by = {(r["model"], r["offset_deg"], r["case"]): r for r in out}
        keys = [(o, c) for o in offs for c in range(a.cases)]
        agree = sum(by[("ref", o, c)]["seated"] == by[("newton", o, c)]["seated"] for o, c in keys)
        summary["agreement"] = f"{agree}/{len(keys)}"
        print("same outcome on", summary["agreement"], "cases")
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        json.dump(dict(summary=summary, cases=sorted(out, key=lambda r: (r["model"], r["case"])), seconds=a.seconds,
                       wall_s=round(time.time() - t0, 1)), open(a.log, "w"), indent=1)
