"""A small stand-in for the G1 29-DoF + Sharpa Wave URDF, for CPU tests.

The real G1 + Sharpa meshes are licensed and not in the repo, so CI cannot build the real scene.
This writes a URDF with the same file name (``g1_29dof_sharpa_mj.urdf``) and the same naming
scheme that ``g1_utter/robot.py`` keys on:

  * leg joints ``{side}_{hip,knee,ankle}_*`` (removed by the scene builder),
    with a mesh foot on ``{side}_ankle_roll_link`` (used to put the feet on the floor);
  * waist (3) and arm (2 x 7) joints;
  * per hand ``{side}_hand_C_MC`` and, per finger, ``{side}_{finger}_PP``/``_DP`` links with
    ``_MCP_FE``/``_DIP`` joints and a fixed ``{side}_{finger}_elastomer`` tip.

Joint names, limits and masses are made up. Only the structure matters: the tests compare two
pipelines (g1_utter MJCF and fad_sim Newton) built from the same file.

  python -m fad_sim.scene.stub_robot /tmp/g1_stub   # then G1_SHARPA_DIR=/tmp/g1_stub
"""
import os
import sys

URDF_NAME = "g1_29dof_sharpa_mj.urdf"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def _box_obj(hx, hy, hz):
    v = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in v]
    for a, b, c, d in f:
        lines += [f"f {a} {b} {c}", f"f {a} {c} {d}"]
    return "\n".join(lines) + "\n"


def _inertial(m, r=0.03):
    i = 0.4 * m * r * r
    return (f'<inertial><origin xyz="0 0 0"/><mass value="{m}"/>'
            f'<inertia ixx="{i}" ixy="0" ixz="0" iyy="{i}" iyz="0" izz="{i}"/></inertial>')


def _link(name, m=0.5, geom=None, visual=None):
    g = ""
    if geom:
        g += f"<collision><origin xyz=\"0 0 0\"/><geometry>{geom}</geometry></collision>"
    if visual:
        g += f"<visual><origin xyz=\"0 0 0\"/><geometry>{visual}</geometry></visual>"
    return f'<link name="{name}">{_inertial(m)}{g}</link>'


def _joint(name, parent, child, xyz, axis="0 1 0", lo=-1.0, hi=1.0, kind="revolute"):
    lim = f'<limit lower="{lo}" upper="{hi}" effort="50" velocity="10"/>' if kind == "revolute" else ""
    ax = f'<axis xyz="{axis}"/>' if kind == "revolute" else ""
    return (f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}" rpy="0 0 0"/>{ax}{lim}</joint>')


def urdf_text():
    sphere = '<sphere radius="0.012"/>'
    parts = ['<robot name="g1_stub">',
             '<mujoco><compiler meshdir="." discardvisual="false" fusestatic="false" balanceinertia="true"/></mujoco>',
             _link("pelvis", 3.0, '<box size="0.2 0.25 0.1"/>')]
    for side, sy in (("left", 1), ("right", -1)):
        parent = "pelvis"
        for k, jn in enumerate(LEG):
            child = f"{side}_{jn}_link"
            xyz = f"0 {sy * 0.1:.3f} -0.05" if k == 0 else ("0 0 -0.35" if jn in ("knee", "ankle_pitch") else "0 0 0")
            geom = f'<mesh filename="foot.obj"/>' if jn == "ankle_roll" else '<capsule radius="0.04" length="0.2"/>'
            parts += [_link(child, 1.0, geom), _joint(f"{side}_{jn}_joint", parent, child, xyz)]
            parent = child
    parent = "pelvis"
    for k, jn in enumerate(WAIST):
        child = "torso_link" if k == len(WAIST) - 1 else f"{jn}_link"
        parts += [_link(child, 2.0 if child == "torso_link" else 0.3, '<box size="0.2 0.2 0.3"/>' if child == "torso_link" else None),
                  _joint(f"{jn}_joint", parent, child, "0 0 0.05" if k == 0 else "0 0 0", axis="0 0 1" if k == 0 else "1 0 0")]
        parent = child
    for side, sy in (("left", 1), ("right", -1)):
        parent = "torso_link"
        for k, jn in enumerate(ARM):
            child = f"{side}_{jn}_link"
            xyz = f"0 {sy * 0.15:.3f} 0.25" if k == 0 else ("0.2 0 0" if jn in ("elbow", "wrist_roll") else "0 0 0")
            lo, hi = (-0.2, 2.0) if jn == "elbow" else (-1.5, 1.5)
            parts += [_link(child, 0.5, '<capsule radius="0.03" length="0.15"/>'),
                      _joint(f"{side}_{jn}_joint", parent, child, xyz, axis="1 0 0" if "roll" in jn else "0 1 0", lo=lo, hi=hi)]
            parent = child
        palm = f"{side}_hand_C_MC"
        parts += [_link(palm, 0.3, '<box size="0.08 0.06 0.02"/>'),
                  _joint(f"{side}_hand_mount", parent, palm, "0.08 0 0", kind="fixed")]
        for i, f in enumerate(FINGERS):
            pp, dp, tip = f"{side}_{f}_PP", f"{side}_{f}_DP", f"{side}_{f}_elastomer"
            y = (i - 2) * 0.018
            parts += [_link(pp, 0.02, '<capsule radius="0.008" length="0.03"/>'),
                      _joint(f"{side}_{f}_MCP_FE", palm, pp, f"0.05 {y:.3f} 0", lo=0.0, hi=1.5),
                      _link(dp, 0.01, '<capsule radius="0.007" length="0.02"/>'),
                      _joint(f"{side}_{f}_DIP", pp, dp, "0.035 0 0", lo=0.0, hi=1.4),
                      _link(tip, 0.005, sphere),
                      _joint(f"{side}_{f}_tip_mount", dp, tip, "0.022 0 0", kind="fixed")]
    parts.append("</robot>")
    return "\n".join(parts) + "\n"


def write(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "foot.obj"), "w") as f:
        f.write(_box_obj(0.1, 0.04, 0.02))
    path = os.path.join(out_dir, URDF_NAME)
    with open(path, "w") as f:
        f.write(urdf_text())
    return path


if __name__ == "__main__":
    print(write(sys.argv[1] if len(sys.argv) > 1 else "/tmp/g1_stub"))
