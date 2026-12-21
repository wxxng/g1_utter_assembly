"""G1 29-DoF + Sharpa Wave robot description for the Newton / Isaac Lab 3 scene (W2).

The MuJoCo reference is ``g1_utter/robot.py`` (upstream, not edited here). Everything that must
match it is read from that module instead of copied: the gain table ``GAINS``, the home pose
``DEFAULT_POSE``, the collision filter (``_robot_spec``: hands collide, the rest is visual,
legs removed) and the work-table layout. So when upstream retunes a gain, this side follows.

What lives here:

* :data:`ACTUATOR_GROUPS` -- the reference gain table as plain data (name, regex, kp, kd, armature),
  used by the Newton builder below and by the Isaac Lab ``ImplicitActuatorCfg`` in ``fad_sim/tasks``;
* :func:`export_robot_mjcf` -- a robot-only MJCF (fixed pelvis, no actuators, joint damping and
  armature zeroed because the actuator config supplies them) for ``ModelBuilder.add_mjcf`` and for
  Isaac Lab's ``MjcfFileCfg``;
* :func:`reference_pd_table` -- the per-joint PD that ``g1_utter.robot.build`` gives each joint, from
  the same inputs, without compiling the reference scene (``robot.build`` fails on mujoco >= 3.7,
  see ``docs/decisions/003-w2-scene.md``).

No torch / isaaclab import here: CPU CI loads this module with mujoco + numpy only.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import mujoco
import numpy as np

from g1_utter import robot as _ref

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF_NAME = "g1_29dof_sharpa_mj.urdf"

# layout, from the reference scene
TABLE_H = _ref.TABLE_H
TABLE_X = _ref.TABLE_X
TABLE_SIZE = _ref.TABLE_SIZE          # half extents x, y
TOP_POS = _ref.TOP_POS                # UTTER top centre (x, y), on the table surface
PELVIS_X = -0.12                      # robot.build attaches the pelvis at x = -0.12
MAXHULL = _ref.MAXHULL

# UTTER top placeholder (used until W1's fad_sim/assets provides the real asset):
# the touch task's tabletop box, plate + rim, in the top's frame (top is upside down on the table)
TOP_HALF = (0.29, 0.21, 0.023)
TOP_CENTER = (0.0, 0.0, -0.020)
TOP_MASS = 1.0                        # kg, README (top 1.0 kg)


@dataclass(frozen=True)
class ActuatorGroup:
    name: str
    pattern: str        # re.search pattern on the joint name, as in g1_utter.robot.GAINS
    kp: float
    kd: float
    armature: float

    @property
    def isaac_expr(self) -> str:
        """The same rule as an Isaac Lab joint_names_expr (Isaac Lab uses re.fullmatch)."""
        return f".*(?:{self.pattern}).*"


_GROUP_NAMES = ("waist", "shoulder_elbow", "wrist", "fingers")
ACTUATOR_GROUPS: tuple[ActuatorGroup, ...] = tuple(
    ActuatorGroup(n, rx.pattern, float(kp), float(kd), float(arm))
    for n, (rx, kp, kd, arm) in zip(_GROUP_NAMES, _ref.GAINS, strict=True)
)
DEFAULT_POSE = dict(_ref.DEFAULT_POSE)


def group_of(joint_name: str) -> ActuatorGroup | None:
    """First matching group, the same rule as robot.build (first GAINS entry that matches wins)."""
    for g in ACTUATOR_GROUPS:
        if re.search(g.pattern, joint_name):
            return g
    return None


def sharpa_dir(path: str | None = None) -> str:
    d = path or os.environ.get("G1_SHARPA_DIR") or _ref.G1_SHARPA_DIR
    if not os.path.isfile(os.path.join(d, URDF_NAME)):
        raise FileNotFoundError(
            f"{URDF_NAME} not found in {d!r}. Set G1_SHARPA_DIR to the G1 + Sharpa mesh folder "
            "(not in the repo), or use fad_sim.scene.stub_robot for tests.")
    return d


def robot_spec(path: str | None = None) -> mujoco.MjSpec:
    """g1_utter.robot._robot_spec on the given mesh folder (legs removed, hand-only collision)."""
    d = sharpa_dir(path)
    old = _ref.G1_SHARPA_DIR
    _ref.G1_SHARPA_DIR = d          # robot.py reads the folder from a module global
    try:
        return _ref._robot_spec()
    finally:
        _ref.G1_SHARPA_DIR = old


def actuated_joints(m: mujoco.MjModel) -> list[str]:
    """Hinge joints that robot.build puts an actuator on, in model order."""
    out = []
    for j in range(m.njnt):
        n = m.joint(j).name
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not n.startswith("sock") and group_of(n):
            out.append(n)
    return out


def pelvis_height(path: str | None = None) -> float:
    """Pelvis z that puts the feet on the floor, as robot.build computes it."""
    s = robot_spec(path)
    w = mujoco.MjSpec()
    w.worldbody.add_frame().attach_body(s.body("pelvis"), "", "")
    m = w.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    foot = [g for g in range(m.ngeom)
            if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    zmin = min(_ref._mesh_min_z(m, d, g) for g in foot)
    return float(s.body("pelvis").pos[2] - zmin)


def export_robot_mjcf(out_dir: str, path: str | None = None) -> str:
    """Robot-only MJCF for Newton / Isaac Lab: fixed pelvis at the origin, no actuators.

    Joint damping and armature are zeroed: the actuator config (ACTUATOR_GROUPS) supplies kd and
    armature, and leaving the URDF values in would add damping twice. Mesh paths are absolute, so
    the file is machine-specific (write it outside the repo or under a git-ignored folder).
    """
    os.makedirs(out_dir, exist_ok=True)
    s = robot_spec(path)
    w = mujoco.MjSpec()
    w.modelname = "g1_sharpa"
    w.compiler.degree = False
    w.worldbody.add_frame().attach_body(s.body("pelvis"), "", "")
    for j in w.joints:
        j.armature = 0.0
        j.damping = np.zeros_like(np.atleast_1d(j.damping)) if np.ndim(j.damping) else 0.0
    w.compile()
    xml = w.to_xml()
    # attach(prefix="") can leave empty nested default classes that the parser rejects (see robot.build)
    prev = None
    while prev != xml:
        prev = xml
        xml = re.sub(r"\n\s*<default/>(?=\n)", "", xml)
    out = os.path.join(out_dir, "g1_sharpa_robot.xml")
    with open(out, "w") as f:
        f.write(xml)
    mujoco.MjModel.from_xml_path(out)  # must load back
    return out


@dataclass(frozen=True)
class JointPD:
    kp: float
    kd: float            # joint damping + actuator velocity gain (both act as -kd * qdot)
    armature: float
    ctrl_lo: float
    ctrl_hi: float
    force_limit: float   # inf when the actuator is not force-limited


def reference_pd_table(path: str | None = None) -> dict[str, JointPD]:
    """Per-joint PD that g1_utter.robot.build assigns, from GAINS and the URDF joint ranges."""
    s = robot_spec(path)
    w = mujoco.MjSpec()
    w.compiler.degree = False
    w.worldbody.add_frame().attach_body(s.body("pelvis"), "", "")
    m = w.compile()
    out = {}
    for n in actuated_joints(m):
        g = group_of(n)
        lo, hi = m.joint(n).range
        out[n] = JointPD(g.kp, g.kd, g.armature, float(lo), float(hi), float("inf"))
    return out


def short_label(name: str) -> str:
    """Newton / USD labels carry a path prefix (``/World/envs/env_0/Robot/left_elbow_joint``)."""
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def actuated_labels(model) -> list[str]:
    """Labels of the joints with a servo in a finalized Newton model, all worlds."""
    ke, start = model.joint_target_ke.numpy(), model.joint_qd_start.numpy()
    return [n for i, n in enumerate(model.joint_label) if start[i + 1] > start[i] and ke[start[i]] > 0]


_robot_dir: str | None = None
_pelvis_z: dict[str, float] = {}


def set_robot_dir(path: str | None) -> None:
    """Robot folder used by pelvis_height_cached (None: G1_SHARPA_DIR)."""
    global _robot_dir
    _robot_dir = path


def pelvis_height_cached() -> float:
    d = sharpa_dir(_robot_dir)
    if d not in _pelvis_z:
        _pelvis_z[d] = pelvis_height(d)
    return _pelvis_z[d]


def export_robot_usd(out_dir: str, path: str | None = None) -> str:
    """Robot USD (MjcPhysics + Newton schemas) from the robot MJCF, via mujoco-usd-converter.

    This is the kit-less route: Isaac Lab's MjcfFileCfg needs the Isaac Sim MJCF importer
    (``isaaclab[importers]``), which does not resolve from PyPI for isaaclab 3.0.0. The converter
    version must match mujoco: 0.6.0 works with mujoco 3.12 (0.10 needs newer mujoco).
    """
    from mujoco_usd_converter import Converter   # optional dependency, GPU stack only

    xml = export_robot_mjcf(out_dir, path)
    usd_dir = os.path.join(out_dir, "usd")
    if os.path.isdir(usd_dir):
        import shutil
        shutil.rmtree(usd_dir)
    out = Converter(scene=False).convert(xml, usd_dir)
    return str(out.path)
