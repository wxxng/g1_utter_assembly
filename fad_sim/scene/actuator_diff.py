"""Compare actuator type and gains between the MuJoCo reference and the Newton scene.

Reads compiled MuJoCo models, so it covers every path that ends in MuJoCo:

* the reference scene from ``g1_utter.robot.build`` (``assets/scene_g1/scene_g1*.xml``),
* the model Newton's ``SolverMuJoCo`` builds (``solver.mj_model``, or the file written by
  ``MJWarpSolverCfg.save_to_mjcf`` / ``SolverMuJoCo(save_to_mjcf=...)`` inside Isaac Lab),
* or a table from ``fad_sim.scene.g1_sharpa.reference_pd_table``.

Per actuated joint it checks: actuator is a joint position servo (gain fixed, bias affine,
bias = [0, -kp, -kv]), kp, the effective damping kd (joint damping + actuator kv, both act as
-kd * qdot), armature, ctrl range, and force limit. Newton puts kd on the actuator while
robot.build puts it on the joint; the effective value is what matters for the dynamics.

  python -m fad_sim.scene.actuator_diff --test TEST.xml [--ref REF.xml] [--json out.json]

Without --ref the reference is g1_sharpa.reference_pd_table() on G1_SHARPA_DIR (what robot.build
assigns). With --ref, a compiled reference scene (assets/scene_g1/scene_g1*.xml).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

import mujoco
import numpy as np

from .g1_sharpa import JointPD, group_of, reference_pd_table


def short(name: str, known=None) -> str:
    """Canonical joint name.

    Newton labels carry a path prefix (``robot/left_elbow_joint``), and SolverMuJoCo flattens the
    body path into the MuJoCo joint name (``g1_sharpa_worldbody_pelvis_..._left_elbow_joint``).
    With ``known`` names, the longest known name that the label ends with (after ``/`` or ``_``) wins.
    """
    n = name.replace("\\", "/").rsplit("/", 1)[-1]
    if known:
        hits = [k for k in known if n == k or n.endswith("_" + k)]
        if hits:
            return max(hits, key=len)
    return n


def pd_table(m: mujoco.MjModel, only_grouped: bool = True, known=None,
             ctrl_from_joint_range: bool = False) -> tuple[dict[str, JointPD], list[str]]:
    """Per-joint effective PD from a compiled model, plus a list of problems found while reading it.

    ctrl_from_joint_range: when an actuator has no ctrl range, use its joint's range instead.
    Newton's SolverMuJoCo writes unlimited ctrl; robot.build sets ctrlrange = joint range. The task
    must then clamp targets to the joint range itself (fad_sim/tasks does, as env_touch.py does).

    With several worlds in one model (MuJoCo CPU with separate_worlds=False), joints repeat;
    the first occurrence of each short name is used and the rest must agree (checked by diff of copies).
    """
    problems = []
    acc: dict[str, dict] = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j = int(m.actuator_trnid[a, 0])
        n = short(m.joint(j).name, known)
        if only_grouped and group_of(n) is None:
            continue
        gp, bp = m.actuator_gainprm[a], m.actuator_biasprm[a]
        e = acc.setdefault(n, {"kp": 0.0, "kv": 0.0, "j": j, "lo": -math.inf, "hi": math.inf, "f": math.inf, "n": 0})
        if m.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED or m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE:
            problems.append(f"{n}: actuator {a} is not a fixed-gain affine-bias servo")
        if gp[0] > 0 and abs(bp[1] + gp[0]) < 1e-9 * max(1.0, gp[0]):   # position servo
            e["kp"] += float(gp[0])
            e["kv"] += float(-bp[2]) if bp[2] <= 0 else 0.0
            if m.actuator_ctrllimited[a]:
                e["lo"], e["hi"] = map(float, m.actuator_ctrlrange[a])
        elif gp[0] > 0 and bp[1] == 0 and abs(bp[2] + gp[0]) < 1e-9 * max(1.0, gp[0]):  # velocity servo
            e["kv"] += float(gp[0])
        else:
            problems.append(f"{n}: actuator {a} has gainprm {gp[:3].tolist()} biasprm {bp[:3].tolist()}")
        if m.actuator_forcelimited[a]:
            e["f"] = min(e["f"], float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))))
        e["n"] += 1
    out = {}
    for n, e in acc.items():
        dof = int(m.jnt_dofadr[e["j"]])
        damping = float(np.atleast_1d(m.dof_damping[dof])[0])
        lo, hi = e["lo"], e["hi"]
        if ctrl_from_joint_range and math.isinf(lo) and math.isinf(hi) and m.jnt_limited[e["j"]]:
            lo, hi = map(float, m.jnt_range[e["j"]])
        out[n] = JointPD(e["kp"], e["kv"] + damping, float(m.dof_armature[dof]), lo, hi, e["f"])
    return out, problems


def collision_problems(m: mujoco.MjModel) -> list[str]:
    """Robot collision filter of robot.build: only hand links collide, no robot-robot contact.

    A robot body is any body whose name ends with a known robot link name pattern; hand links are
    those matched by g1_utter.robot.HAND_COLLIDE (on the name's tail, since Newton flattens paths).
    """
    from g1_utter.robot import HAND_COLLIDE, FINGER  # noqa: F401
    robot_rx = re.compile(r"(pelvis|torso|waist|shoulder|elbow|wrist|hip|knee|ankle|hand|thumb|index|middle|ring|pinky)")

    def tail_match(rx, name):
        return any(rx.search(name[i:]) and (i == 0 or name[i - 1] in "_/") for i in range(len(name)))

    def is_hand(name):
        return tail_match(HAND_COLLIDE, name)

    errs, robot_geoms = [], []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        b = m.body(m.geom_bodyid[g]).name
        if m.geom_bodyid[g] == 0 or not robot_rx.search(b):
            continue
        if not is_hand(b):
            errs.append(f"non-hand robot body collides: {b[-60:]}")
        robot_geoms.append(g)
    # exclude_signature = (body1 << 16) + body2, body1 < body2; Newton's filter pairs land here
    excluded = {(int(m.exclude_signature[i]) >> 16, int(m.exclude_signature[i]) & 0xFFFF) for i in range(m.nexclude)}
    for i in robot_geoms:
        for j in robot_geoms:
            if j <= i:
                continue
            bi, bj = int(m.geom_bodyid[i]), int(m.geom_bodyid[j])
            if bi == bj or (min(bi, bj), max(bi, bj)) in excluded:
                continue
            if (m.geom_contype[i] & m.geom_conaffinity[j]) or (m.geom_contype[j] & m.geom_conaffinity[i]):
                errs.append(f"robot self-collision allowed: {m.body(bi).name[-40:]} / {m.body(bj).name[-40:]}")
    return sorted(set(errs))


def diff(ref: dict[str, JointPD], test: dict[str, JointPD], rtol=1e-6, atol=1e-9,
         force_limit_min: float | None = None) -> list[str]:
    """List of mismatches; empty means equal.

    force_limit_min: if set, a finite force limit in ``test`` passes when it is >= this value
    (Newton always writes a forcerange; a large one is equivalent to robot.build's unlimited actuator).
    """
    errs = []
    for n in sorted(set(ref) - set(test)):
        errs.append(f"{n}: actuated in reference, missing in test")
    for n in sorted(set(test) - set(ref)):
        errs.append(f"{n}: actuated in test, not in reference")
    for n in sorted(set(ref) & set(test)):
        r, t = ref[n], test[n]
        for f in ("kp", "kd", "armature", "ctrl_lo", "ctrl_hi"):
            a, b = getattr(r, f), getattr(t, f)
            # joint ranges pass through MJCF text (6 digits), so they get a looser bound [rad]
            tol = dict(rel_tol=rtol, abs_tol=1e-5 if f.startswith("ctrl_") else atol)
            if not (math.isinf(a) and math.isinf(b) and a == b) and not math.isclose(a, b, **tol):
                errs.append(f"{n}: {f} ref {a:.6g} test {b:.6g}")
        if math.isinf(r.force_limit) and not math.isinf(t.force_limit):
            if force_limit_min is None or t.force_limit < force_limit_min:
                errs.append(f"{n}: force_limit ref unlimited test {t.force_limit:.6g}")
        elif not math.isinf(r.force_limit) and not math.isclose(r.force_limit, t.force_limit, rel_tol=rtol):
            errs.append(f"{n}: force_limit ref {r.force_limit:.6g} test {t.force_limit:.6g}")
    return errs


def summary(table: dict[str, JointPD]) -> dict:
    by = {}
    for n, pd in table.items():
        g = group_of(n)
        by.setdefault(g.name if g else "?", []).append(pd)
    return {k: {"n": len(v), "kp": sorted({p.kp for p in v}), "kd": sorted({round(p.kd, 9) for p in v}),
                "armature": sorted({p.armature for p in v})} for k, v in by.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="", help="reference MJCF; default: reference_pd_table(G1_SHARPA_DIR)")
    ap.add_argument("--test", required=True, help="MJCF to check, e.g. the MJWarpSolverCfg.save_to_mjcf dump")
    ap.add_argument("--force-limit-min", type=float, default=1e5)
    ap.add_argument("--ctrl-from-joint-range", action="store_true",
                    help="test model has unlimited ctrl (Newton); compare joint ranges instead")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.ref:
        ref, p1 = pd_table(mujoco.MjModel.from_xml_path(a.ref))
    else:
        ref, p1 = reference_pd_table(), []
    test, p2 = pd_table(mujoco.MjModel.from_xml_path(a.test), known=list(ref),
                       ctrl_from_joint_range=a.ctrl_from_joint_range)
    errs = p1 + p2 + diff(ref, test, force_limit_min=a.force_limit_min)
    errs += collision_problems(mujoco.MjModel.from_xml_path(a.test))
    res = {"ref": a.ref or "reference_pd_table", "test": a.test, "n_ref": len(ref), "n_test": len(test), "errors": errs,
           "ref_summary": summary(ref), "test_summary": summary(test), "pass": not errs}
    print(json.dumps(res, indent=1, default=str))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
