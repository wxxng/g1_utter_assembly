"""G1 + Sharpa work-table scene on Newton (ModelBuilder + SolverMuJoCo), without Isaac Lab.

Used for the G6 throughput gate and for CPU checks of the robot import and actuator mapping.
The Isaac Lab task in ``fad_sim/tasks`` builds the same scene through its own scene config;
both take gains from ``fad_sim.scene.g1_sharpa.ACTUATOR_GROUPS``.

Scene (same layout as g1_utter.robot.build):
  * ground plane, static work table (box, top at TABLE_H);
  * G1 + Sharpa, pelvis fixed at (PELVIS_X, 0, pelvis_height), legs removed, only hands collide,
    no self-collision, position servos on waist / arms / fingers with the reference gains;
  * UTTER: W1's convex-thread table (``fad_sim.thread.convex.build_utter_convex``) at robot.build's
    top / leg poses when W1's code is present, otherwise a placeholder free box for the top.
  * every colliding shape carries explicit MuJoCo contype / conaffinity in one mask domain
    (robot 2 / 1, world and UTTER 1 / 3, thread pieces bit 8), so SolverMuJoCo keeps them.

  python -m fad_sim.scene.newton_scene --worlds 4 --steps 200 --device cpu   # smoke
  python -m fad_sim.scene.newton_scene --worlds 1024 --steps 2000 --device cuda:0 \
      --json bench/results/G6_<date>.json                                     # gate G6

G6 divides physics_steps_per_s by the MJWarp reference (105k, README, full G1 scene with convex
threads at 1024 worlds, dt 1 ms). Until W1's UTTER asset is in fad_sim/assets the scene has the
placeholder top only, so the ratio is an upper bound, not the gate value (result says which).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import warp as wp

import newton
from newton import JointTargetMode

from . import g1_sharpa as gs

EFFORT_UNLIMITED = 1.0e6   # robot.build: forcelimited=False; Newton always writes a forcerange
G6_REFERENCE = 105000.0    # physics steps/s, MJWarp, full G1 scene, 1024 worlds (bench/gates.yaml)


def _quat_xyzw(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return wp.quat(float(a[0] * s), float(a[1] * s), float(a[2] * s), math.cos(angle / 2))


def apply_actuator_groups(builder: newton.ModelBuilder, joint_ids=None) -> dict[str, int]:
    """Position servos with the reference gains, the way Isaac Lab's ImplicitActuatorCfg does it.

    Sets joint_target_mode / ke / kd, armature, effort limit on every DOF whose joint name matches
    a group; zeroes passive joint damping on those DOFs (kd lives on the servo). Returns counts per group.
    """
    counts: dict[str, int] = {}
    joints = range(builder.joint_count) if joint_ids is None else joint_ids
    for j in joints:
        name = gs.short_label(builder.joint_label[j])
        g = gs.group_of(name)
        if g is None or builder.joint_type[j] != newton.JointType.REVOLUTE:
            continue
        d = builder.joint_qd_start[j]
        builder.joint_target_mode[d] = int(JointTargetMode.POSITION)
        builder.joint_target_ke[d] = g.kp
        builder.joint_target_kd[d] = g.kd
        builder.joint_armature[d] = g.armature
        builder.joint_effort_limit[d] = EFFORT_UNLIMITED
        if hasattr(builder, "joint_damping"):
            builder.joint_damping[d] = 0.0
        counts[g.name] = counts.get(g.name, 0) + 1
    return counts


def home_joint_q(builder: newton.ModelBuilder) -> None:
    for j in range(builder.joint_count):
        name = gs.short_label(builder.joint_label[j])
        if name in gs.DEFAULT_POSE:
            builder.joint_q[builder.joint_q_start[j]] = gs.DEFAULT_POSE[name]
            builder.joint_target_q[builder.joint_q_start[j]] = gs.DEFAULT_POSE[name]


def add_utter_placeholder(builder: newton.ModelBuilder) -> int:
    """Upside-down top as one free box resting on the work table."""
    hx, hy, hz = gs.TOP_HALF
    cz = -gs.TOP_CENTER[2]           # box centre is 2 cm above the top origin when upside down
    # the reference attaches UTTER with yaw +90 deg (long side along y) and the top upside down
    q = _quat_xyzw((0, 0, 1), math.pi / 2) * _quat_xyzw((1, 0, 0), math.pi)
    z = gs.TABLE_H + hz + 1e-3
    b = builder.add_body(xform=wp.transform(wp.vec3(gs.TOP_POS[0], gs.TOP_POS[1], z), q), label="top")  # free joint added
    cfg = newton.ModelBuilder.ShapeConfig(density=gs.TOP_MASS / (8 * hx * hy * hz), mu=0.6)
    builder.add_shape_box(b, hx=hx, hy=hy, hz=hz, cfg=cfg, label="top_box")
    del cz
    return b


def utter_world_poses() -> tuple[wp.transform, list[wp.transform]]:
    """Top and leg poses of robot.build in world coordinates.

    robot.build attaches utter.xml at frame F = (TOP_POS, TABLE_H, yaw +90 deg). In utter.xml the top
    is at (0, 0, 0.0005) upside down (quat x 180 deg). The legs lie on the table along world -x
    (foot -> stub), foot at x = LEG_FOOT_X, y = LEG_YS[k], 0.022 m above the table (utter.xml leg z).
    """
    from g1_utter import robot as ref
    qf = _quat_xyzw((0, 0, 1), math.pi / 2)
    frame = wp.transform(wp.vec3(gs.TOP_POS[0], gs.TOP_POS[1], gs.TABLE_H), qf)
    top_local = wp.transform(wp.vec3(0.0, 0.0, 0.0005), _quat_xyzw((1, 0, 0), math.pi))
    top = wp.transform_multiply(frame, top_local)
    q_leg = _quat_xyzw((0, 1, 0), -math.pi / 2)        # euler (0, -90 deg, 0): local +z -> world -x
    legs = [wp.transform(wp.vec3(ref.LEG_FOOT_X, y, gs.TABLE_H + 0.022), q_leg) for y in ref.LEG_YS]
    return top, legs


def _set_attr(builder, key, idx, value):
    attr = builder.custom_attributes.get(key)
    if attr is None:
        return
    if attr.values is None:
        attr.values = {}
    attr.values[idx] = value


def tag_collision_masks(builder: newton.ModelBuilder, shapes, contype: int, conaffinity: int, domain: int) -> int:
    """Give shapes explicit MuJoCo contype / conaffinity in one mask domain.

    SolverMuJoCo keeps authored masks only when every colliding shape in the model carries them in the
    same domain (W1's UTTER uses fad_sim.assets.utter.MASK_DOMAIN). Otherwise it regenerates all masks
    from collision groups and the thread pieces (bit 8) would also touch hands and floor.
    """
    n = 0
    for i in shapes:
        if not (builder.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)):
            continue
        _set_attr(builder, "mujoco:contype", i, int(contype))
        _set_attr(builder, "mujoco:conaffinity", i, int(conaffinity))
        _set_attr(builder, "mujoco:collision_mask_domain", i, int(domain))
        n += 1
    return n


def unify_mask_domain(builder: newton.ModelBuilder, domain: int) -> None:
    """One mask domain for all colliding shapes that already carry explicit contype / conaffinity."""
    ct = builder.custom_attributes.get("mujoco:contype")
    if ct is None or not ct.values:
        return
    for i in range(builder.shape_count):
        if (builder.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)) and i in ct.values:
            _set_attr(builder, "mujoco:collision_mask_domain", i, int(domain))


# robot.build: robot (hand) geoms contype 2 / conaffinity 1, world and UTTER geoms 1 / 3
ROBOT_MASK = (2, 1)
WORLD_MASK = (1, 3)
DEFAULT_MASK_DOMAIN = 7001


def mask_domain() -> int:
    try:
        from fad_sim.assets.utter import MASK_DOMAIN
        return int(MASK_DOMAIN)
    except ImportError:
        return DEFAULT_MASK_DOMAIN


def build_world(robot_mjcf: str, utter: str = "auto") -> tuple[newton.ModelBuilder, dict]:
    """One world: robot + table + UTTER.

    utter: auto (W1 convex-thread table if fad_sim.thread.convex exists, else placeholder) | convex
    (W1 table with convex threads) | plain (W1 table, no threads) | placeholder | none.
    """
    domain = mask_domain()
    wb = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(wb)
    s0 = wb.shape_count
    wb.add_mjcf(robot_mjcf, floating=False, enable_self_collisions=False, mesh_maxhullvert=gs.MAXHULL,
                xform=wp.transform(wp.vec3(gs.PELVIS_X, 0.0, gs.pelvis_height_cached()), wp.quat_identity()))
    info = {"robot_joints": wb.joint_count, "groups": apply_actuator_groups(wb)}
    info["robot_colliders"] = tag_collision_masks(wb, range(s0, wb.shape_count), *ROBOT_MASK, domain)
    home_joint_q(wb)
    # static work table
    tcfg = newton.ModelBuilder.ShapeConfig(mu=0.8)
    i = wb.add_shape_box(-1, xform=wp.transform(wp.vec3(gs.TABLE_X, 0.0, gs.TABLE_H / 2), wp.quat_identity()),
                         hx=gs.TABLE_SIZE[0], hy=gs.TABLE_SIZE[1], hz=gs.TABLE_H / 2, cfg=tcfg, label="work_table")
    tag_collision_masks(wb, [i], *WORLD_MASK, domain)
    info["utter"] = "none"
    if utter == "none":
        return wb, info
    kind = utter
    if utter == "auto":
        try:
            import fad_sim.thread.convex  # noqa: F401  (W1)
            kind = "convex"
        except ImportError:
            kind = "placeholder"
    if kind in ("convex", "plain"):
        top, legs = utter_world_poses()
        if kind == "convex":
            from fad_sim.thread.convex import build_utter_convex
            _, h, tinfo = build_utter_convex(wb, ground=False, top_xform=top, leg_xforms=legs)
            info["thread"] = {k: v for k, v in tinfo.items() if k == "pieces"}
        else:
            from fad_sim.assets.utter import add_utter
            add_utter(wb, ground=False, top_xform=top, leg_xforms=legs)
        info["utter"] = f"fad_sim.{kind}"
    elif kind == "placeholder":
        s1 = wb.shape_count
        add_utter_placeholder(wb)
        tag_collision_masks(wb, range(s1, wb.shape_count), *WORLD_MASK, domain)
        info["utter"] = "placeholder"
    else:
        raise ValueError(f"utter must be auto, convex, plain, placeholder or none; got {utter!r}")
    return wb, info


def build_scene(robot_mjcf: str, worlds: int, utter: str = "auto", spacing=(3.0, 3.0, 0.0)):
    wb, info = build_world(robot_mjcf, utter)
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.replicate(wb, worlds, spacing=spacing)
    g = b.add_ground_plane()
    tag_collision_masks(b, [g], *WORLD_MASK, mask_domain())
    # replicate() renumbers mask domains per source builder; put every colliding shape back into one
    unify_mask_domain(b, mask_domain())
    return b.finalize(), info


def make_solver(model, dt=0.001, use_mujoco_cpu=False, nconmax=None, njmax=None, save_to_mjcf=None, utter=""):
    """Solver settings.

    With W1's convex-thread table: W1's make_solver (SOLVER_KW: implicitfast, elliptic, impratio 10,
    nconmax / njmax 1024, multiccd; CPU midphase off, see W1). Otherwise the reference scene's
    options: implicitfast, pyramidal cone, Newton solver.
    """
    if utter == "fad_sim.convex":
        from fad_sim.thread.convex import make_solver as w1_make_solver
        kw = {k: v for k, v in (("nconmax", nconmax), ("njmax", njmax), ("save_to_mjcf", save_to_mjcf)) if v}
        return w1_make_solver(model, cpu=use_mujoco_cpu, **kw)
    return newton.solvers.SolverMuJoCo(
        model, use_mujoco_cpu=use_mujoco_cpu, integrator="implicitfast", cone="pyramidal", solver="newton",
        nconmax=nconmax, njmax=njmax, use_mujoco_contacts=True, save_to_mjcf=save_to_mjcf)


def run(robot_mjcf, worlds, steps, dt=0.001, device=None, utter="auto", use_mujoco_cpu=None, graph=True,
        nconmax=None, njmax=None, warmup=10):
    """Step the scene with zero action (targets at home) and time it. Returns a result dict."""
    device = device or wp.get_preferred_device()
    # MuJoCo CPU handles one world only; more worlds on a CPU device run MJWarp kernels on the CPU
    cpu = (str(device).startswith("cpu") and worlds == 1) if use_mujoco_cpu is None else use_mujoco_cpu
    with wp.ScopedDevice(device):
        t0 = time.time()
        model, info = build_scene(robot_mjcf, worlds, utter)
        solver = make_solver(model, dt, use_mujoco_cpu=cpu, nconmax=nconmax, njmax=njmax, utter=info["utter"])
        s0, s1, ctrl = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        init_s = time.time() - t0

        def one():
            nonlocal s0, s1
            solver.step(s0, s1, ctrl, None, dt)
            s0, s1 = s1, s0

        for _ in range(warmup):
            one()
        g = None
        if graph and wp.get_device().is_cuda:
            # two steps per graph keeps the state swap consistent
            with wp.ScopedCapture() as cap:
                one()
                one()
            g = cap.graph
        wp.synchronize()
        t = time.time()
        if g is not None:
            for _ in range(steps // 2):
                wp.capture_launch(g)
            n = 2 * (steps // 2)
        else:
            for _ in range(steps):
                one()
            n = steps
        wp.synchronize()
        wall = time.time() - t
        q = s0.joint_q.numpy()
        res = {
            "worlds": worlds, "steps": n, "dt": dt, "device": str(device), "mujoco_cpu": cpu, "cuda_graph": g is not None,
            "init_s": round(init_s, 2), "wall_s": round(wall, 3),
            "physics_steps_per_s": round(worlds * n / wall, 1), "finite": bool(np.isfinite(q).all()),
            "nu": int(solver.mj_model.nu), "njnt_per_world": int(solver.mj_model.njnt) // (1 if not cpu else worlds),
            **info,
        }
        if wp.get_device().is_cuda:
            import subprocess
            try:
                res["gpu_memory_gb"] = round(wp.get_device().total_memory / 1e9 - wp.get_device().free_memory / 1e9, 2)
                res["gpu_name"] = wp.get_device().name
                res["nvidia_smi"] = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.used,driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception as e:  # noqa: BLE001
                res["gpu_memory_error"] = str(e)
        return res, model, solver, s0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--device", default=None)
    ap.add_argument("--utter", default="auto", choices=["auto", "convex", "plain", "placeholder", "none"])
    ap.add_argument("--robot-dir", default=None, help="G1 + Sharpa folder (default: G1_SHARPA_DIR)")
    ap.add_argument("--out-dir", default="assets/scene_newton", help="where the robot MJCF is written (git-ignored)")
    ap.add_argument("--nconmax", type=int, default=None)
    ap.add_argument("--njmax", type=int, default=None)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    gs.set_robot_dir(a.robot_dir)
    xml = gs.export_robot_mjcf(a.out_dir, a.robot_dir)
    res, *_ = run(xml, a.worlds, a.steps, a.dt, a.device, a.utter, nconmax=a.nconmax, njmax=a.njmax)
    res["G6"] = {
        "physics_steps_per_s_ratio": round(res["physics_steps_per_s"] / G6_REFERENCE, 4),
        "comparable": res["utter"] == "fad_sim.convex" and a.worlds == 1024 and a.dt == 0.001,
        "note": "reference 105k = MJWarp full G1 scene with convex threads; placeholder top is not comparable",
    }
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
