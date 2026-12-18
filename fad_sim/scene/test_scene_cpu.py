"""CPU checks for the W2 G1 + Sharpa scene, on a stub robot (the real meshes are not in the repo).

  python -m fad_sim.scene.test_scene_cpu [--robot-dir DIR] [--log bench/results/ci_w2_scene.json]
  python -m fad_sim.scene.test_scene_cpu --isaaclab        # also the Isaac Lab task (needs isaaclab)

Checks (each prints PASS / FAIL / SKIP; exit code 1 on any FAIL):
  ref_table      reference_pd_table: one servo per waist / arm / finger joint, gains from GAINS
  ref_build      on mujoco < 3.7 only: robot.build's compiled scene has exactly that table
                 (robot.build raises on mujoco >= 3.7, see docs/decisions/003-w2-scene.md)
  robot_mjcf     exported robot MJCF: no actuators, zero joint damping / armature, no leg joints,
                 only hand links collide
  newton_pd      Newton SolverMuJoCo model (1 world, MuJoCo CPU): every actuated joint has the
                 reference kp, effective kd, armature, joint range; no others
  newton_coll    same model: only hand links collide, no robot self-collision
  newton_idle    0.5 s with targets at home: state finite, placeholder top moves < 1 mm in xy
  newton_utter   with W1's convex-thread UTTER (skipped until fad_sim/thread/convex.py exists):
                 SolverMuJoCo keeps the authored masks (hands 2/1, world 1/3, threads bit 8: thread
                 pieces touch neither hands nor floor), top / legs at robot.build's poses, 0.5 s finite
  isaaclab_*     (--isaaclab) env builds kit-less on CPU, 50 zero-action steps, the
                 save_to_mjcf dump passes the same PD and collision checks
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from fad_sim.scene import actuator_diff as ad  # noqa: E402
from fad_sim.scene import g1_sharpa as gs  # noqa: E402
from fad_sim.scene import stub_robot  # noqa: E402

RESULTS: dict[str, dict] = {}


def record(name, ok, **info):
    status = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
    RESULTS[name] = {"status": status, **info}
    extra = " ".join(f"{k}={v}" for k, v in info.items() if k != "errors")
    print(f"{status:4} {name} {extra}")
    for e in info.get("errors", [])[:10]:
        print("     ", e)


def mj_version():
    return tuple(int(x) for x in mujoco.__version__.split(".")[:2])


def check_reference(robot_dir):
    ref = gs.reference_pd_table(robot_dir)
    counts = ad.summary(ref)
    want = {"waist": 3, "shoulder_elbow": 8, "wrist": 6}
    errs = [f"{k}: {counts.get(k, {}).get('n')} joints, want {n}" for k, n in want.items()
            if counts.get(k, {}).get("n") != n]
    if not counts.get("fingers", {}).get("n"):
        errs.append("no finger joints")
    record("ref_table", not errs, n=len(ref), errors=errs,
           groups={k: v["n"] for k, v in counts.items()})

    if mj_version() >= (3, 7):
        record("ref_build", None, reason=f"robot.build needs mujoco < 3.7 (have {mujoco.__version__})")
    else:
        from g1_utter import robot
        old = robot.G1_SHARPA_DIR
        robot.G1_SHARPA_DIR = robot_dir
        try:
            _, m = robot.build(out_dir=tempfile.mkdtemp(), coupling="simple")
        finally:
            robot.G1_SHARPA_DIR = old
        built, probs = ad.pd_table(m)
        errs = probs + ad.diff(ref, built)
        record("ref_build", not errs, mujoco=mujoco.__version__, n=len(built), errors=errs)
    return ref


def check_robot_mjcf(robot_dir, out_dir):
    xml = gs.export_robot_mjcf(out_dir, robot_dir)
    m = mujoco.MjModel.from_xml_path(xml)
    errs = []
    if m.nu:
        errs.append(f"{m.nu} actuators, want 0")
    if np.any(m.dof_damping != 0) or np.any(m.dof_armature != 0):
        errs.append("joint damping / armature not zero")
    from g1_utter.robot import LEG
    legs = [m.joint(j).name for j in range(m.njnt) if LEG.search(m.joint(j).name)]
    if legs:
        errs.append(f"leg joints left: {legs[:3]}")
    errs += ad.collision_problems(m)
    record("robot_mjcf", not errs, njnt=m.njnt, ngeom=m.ngeom, errors=errs)
    return xml


def check_newton(xml, ref):
    try:
        import warp as wp
        from fad_sim.scene import newton_scene as ns
    except ImportError as e:
        for n in ("newton_pd", "newton_coll", "newton_idle"):
            record(n, None, reason=f"newton not installed ({e})")
        return
    wp.config.quiet = True
    t = time.time()
    res, model, solver, s0 = ns.run(xml, worlds=1, steps=500, dt=0.001, device="cpu", utter="placeholder",
                                    use_mujoco_cpu=True, warmup=0)
    m = solver.mj_model
    test, probs = ad.pd_table(m, known=list(ref), ctrl_from_joint_range=True)
    errs = probs + ad.diff(ref, test, force_limit_min=1e5)
    record("newton_pd", not errs, n=len(test), nu=int(m.nu), errors=errs)
    errs = ad.collision_problems(m)
    record("newton_coll", not errs, errors=errs)

    # top: free body, the last one; compare with where it was put
    q = s0.joint_q.numpy()
    top0 = np.array([gs.TOP_POS[0], gs.TOP_POS[1]])
    top_xy = q[-7:-5]
    drift_mm = float(np.linalg.norm(top_xy - top0) * 1000)
    ok = bool(res["finite"]) and drift_mm < 1.0
    record("newton_idle", ok, sim_s=round(res["steps"] * res["dt"], 3), top_xy_drift_mm=round(drift_mm, 4),
           finite=res["finite"], wall_s=round(time.time() - t, 1),
           errors=[] if ok else [f"finite={res['finite']} top drift {drift_mm:.3f} mm"])


def check_newton_utter(xml, ref):
    try:
        import fad_sim.thread.convex  # noqa: F401  (W1)
        from fad_sim.scene import newton_scene as ns
    except ImportError as e:
        record("newton_utter", None, reason=f"W1 convex UTTER not present ({e})")
        return
    res, model, solver, s0 = ns.run(xml, worlds=1, steps=500, dt=0.001, device="cpu", utter="convex",
                                    use_mujoco_cpu=True, warmup=0)
    m = solver.mj_model
    errs = []
    masks = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            masks.setdefault((int(m.geom_contype[g]), int(m.geom_conaffinity[g])), 0)
            masks[(int(m.geom_contype[g]), int(m.geom_conaffinity[g]))] += 1
    hand = (2, 1)
    thread = [k for k in masks if k[0] == 8 and k[1] == 8]
    if hand not in masks:
        errs.append(f"robot masks not preserved: {sorted(masks)}")
    if not thread:
        errs.append(f"thread masks (8/8) not preserved: {sorted(masks)}")
    for a in thread:
        for b in masks:
            if b in ((2, 1), (1, 3)) and ((a[0] & b[1]) or (b[0] & a[1])):
                errs.append(f"thread pieces {a} collide with {b}")
    errs += ad.diff(ref, ad.pd_table(m, known=list(ref), ctrl_from_joint_range=True)[0], force_limit_min=1e5)
    top, legs = ns.utter_world_poses()
    import warp as wp
    q = s0.joint_q.numpy()
    n_act = len(ref)
    free = q[n_act:].reshape(-1, 7)
    want = [top] + legs
    # after 0.5 s the parts may settle onto the table: compare xy only (z within 2 cm)
    for k, (got, w) in enumerate(zip(free, want)):
        wp_ = np.array(wp.transform_get_translation(w))
        if np.linalg.norm(got[:2] - wp_[:2]) > 0.005 or abs(got[2] - wp_[2]) > 0.02:
            errs.append(f"free body {k} at {np.round(got[:3], 4)}, placed at {np.round(wp_, 4)}")
    if not res["finite"]:
        errs.append("state not finite")
    record("newton_utter", not errs, utter=res["utter"], ngeom=int(m.ngeom), masks=len(masks), errors=errs)


def check_isaaclab(robot_dir, ref):
    try:
        import gymnasium as gym
        import torch
        from isaaclab.app import launch_simulation
        from isaaclab_tasks.utils import resolve_task_config
        import fad_sim.tasks  # noqa: F401
    except ImportError as e:
        record("isaaclab_env", None, reason=f"isaaclab not installed ({e})")
        return
    dump = os.path.join(tempfile.mkdtemp(), "isaaclab_mjwarp.xml")
    os.environ["FAD_SAVE_MJCF"] = dump
    os.environ["G1_SHARPA_DIR"] = robot_dir
    task = "Fad-G1Sharpa-Touch-Direct"
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.sim.physics.solver_cfg.save_to_mjcf = dump
    env_cfg.scene.num_envs = 2
    env_cfg.sim.device = "cpu"
    with launch_simulation(env_cfg, {"headless": True, "device": "cpu"}):
        env = gym.make(task, cfg=env_cfg)
        u = env.unwrapped
        env.reset()
        a = torch.zeros(u.num_envs, u.cfg.action_space)
        for _ in range(50):
            obs, rew, term, trunc, _ = env.step(a)
        finite = bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all())
        info = {"num_actions": int(u.cfg.action_space), "obs_dim": int(obs["policy"].shape[-1]),
                "terminated": int(term.sum()), "finite": finite}
        env.close()
    record("isaaclab_env", finite and info["terminated"] == 0, **info,
           errors=[] if finite else ["non-finite obs or reward"])
    m = mujoco.MjModel.from_xml_path(dump)
    test, probs = ad.pd_table(m, known=list(ref), ctrl_from_joint_range=True)
    errs = probs + ad.diff(ref, test, force_limit_min=1e5)
    record("isaaclab_pd", not errs, n=len(test), nu=int(m.nu), errors=errs)
    record("isaaclab_coll", not (errs := ad.collision_problems(m)), errors=errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-dir", default="", help="real G1 + Sharpa folder; default: a stub robot")
    ap.add_argument("--isaaclab", action="store_true")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="w2_scene_")
    robot_dir = a.robot_dir or os.path.dirname(stub_robot.write(os.path.join(tmp, "g1_stub")))
    gs.set_robot_dir(robot_dir)
    ref = check_reference(robot_dir)
    xml = check_robot_mjcf(robot_dir, os.path.join(tmp, "robot"))
    check_newton(xml, ref)
    check_newton_utter(xml, ref)
    if a.isaaclab:
        check_isaaclab(robot_dir, ref)
    fails = [k for k, v in RESULTS.items() if v["status"] == "FAIL"]
    out = {"robot": "stub" if not a.robot_dir else a.robot_dir, "mujoco": mujoco.__version__,
           "checks": RESULTS, "pass": not fails}
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        with open(a.log, "w") as f:
            json.dump(out, f, indent=1, default=str)
    print("FAILED:" if fails else "all checks passed", " ".join(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
