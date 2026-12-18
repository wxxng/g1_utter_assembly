"""G1 on CPU: start-angle sweep (4 sockets x 36 yaws = 144 cases) on the MJCF reference and on the
Newton-built model compiled by SolverMuJoCo, both stepped with MuJoCo CPU (float64, one case per process).

Case c: socket k = c % 4, leg j = (k + 1) % 4, start yaw = 10 deg * (c // 4). Controller and seat test as in
tests/test_convex_thread.py (push 2 N, torque about the axis, seated when the tip is within 1.5 mm of the seat).

  python tests/newton/sweep_start_angles.py --model both --procs 4 --log bench/results/g1_cpu_sweep.json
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
    which, c, seconds = args
    from fad_sim.assets.utter import load_params
    P = load_params()
    m, q0, frame, tip = models(which)
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    k, j, yaw = c % 4, (c % 4 + 1) % 4, math.radians(10.0 * (c // 4))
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
            spin = v[:3] @ zs; tau = float(np.clip(0.12 + 0.004 * (2 * math.pi - spin), -0.3, 0.3))
        d.xfrc_applied[l] = np.r_[2 * zs, tau * zs]
        mujoco.mj_step(m, d)
        if i % 10 == 9:
            depth = float((d.site_xpos[ti] - frame(d, k)[0]) @ frame(d, k)[1][:, 2])
            if not np.isfinite(depth):
                break
            if depth > P["stub_len"] - 0.0015:
                t_seat = t_seat if t_seat is not None else d.time
            else:
                t_seat = None
    return dict(model=which, case=c, socket=k, leg=j, yaw_deg=10.0 * (c // 4), final_depth_mm=1000 * depth,
                seated=bool(depth > P["stub_len"] - 0.0015), t_seat=t_seat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="both", choices=["ref", "newton", "both"])
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--cases", type=int, default=144)
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    which = ["ref", "newton"] if a.model == "both" else [a.model]
    jobs = [(w, c, a.seconds) for w in which for c in range(a.cases)]
    t0 = time.time(); out = []
    with mp.get_context("fork").Pool(a.procs) as pool:
        for r in pool.imap_unordered(run_case, jobs):
            out.append(r)
            if len(out) % 24 == 0:
                print(f"{len(out)}/{len(jobs)} done ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for w in which:
        rs = sorted([r for r in out if r["model"] == w], key=lambda r: r["case"])
        ok = [r for r in rs if r["seated"]]
        ts = [r["t_seat"] for r in ok if r["t_seat"] is not None]
        summary[w] = dict(seated=len(ok), cases=len(rs), not_seated=[(r["socket"], r["yaw_deg"], round(r["final_depth_mm"], 2)) for r in rs if not r["seated"]],
                          t_seat_median_s=float(np.median(ts)) if ts else None, t_seat_max_s=float(max(ts)) if ts else None)
        print(f"{w}: seated {len(ok)}/{len(rs)}  t_seat median {summary[w]['t_seat_median_s']} max {summary[w]['t_seat_max_s']}  not seated {summary[w]['not_seated']}")
    if len(which) == 2:
        by = {(r["model"], r["case"]): r for r in out}
        agree = sum(by[("ref", c)]["seated"] == by[("newton", c)]["seated"] for c in range(a.cases))
        summary["agreement"] = f"{agree}/{a.cases}"
        print("same outcome on", summary["agreement"], "cases")
    if a.log:
        os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
        json.dump(dict(summary=summary, cases=sorted(out, key=lambda r: (r["model"], r["case"])), seconds=a.seconds,
                       wall_s=round(time.time() - t0, 1)), open(a.log, "w"), indent=1)
