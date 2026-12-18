"""Isaac Lab 3 (Newton / MJWarp) config for the "touch the tabletop" smoke task.

Port of ``g1_utter/env_touch.py`` (MuJoCo Warp, hand-written batching) to an Isaac Lab DirectRLEnv.
Same robot simplifications, gains, control rate, action map, reward and termination. Differences
are listed in ``docs/decisions/003-w2-scene.md``; the main ones:

* the UTTER top is a placeholder box until W1's Newton asset lands (no legs, no thread);
* hand points are body origins (``body_link_pos_w``), not collision-geom centres;
* ctrl clamping to the joint range happens in the task (Newton writes unlimited ctrl).

Needs G1_SHARPA_DIR (G1 + Sharpa meshes, not in the repo). The robot MJCF is regenerated from it
into ``assets/scene_newton/`` (git-ignored) when the config is built.
"""
from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from fad_sim.scene import g1_sharpa as gs

ROBOT_OUT_DIR = os.path.join(gs.ROOT, "assets", "scene_newton")

# yaw +90 deg (long side along y) then upside down, as robot.build places UTTER; (x, y, z, w)
_S = math.sqrt(0.5)
TOP_ROT_XYZW = (_S, _S, 0.0, 0.0)


def robot_actuators(effort_limit: float = 1.0e6) -> dict[str, ImplicitActuatorCfg]:
    """One implicit PD group per row of g1_utter.robot.GAINS (kd on the servo, not the joint)."""
    return {
        g.name: ImplicitActuatorCfg(
            joint_names_expr=[g.isaac_expr], stiffness=g.kp, damping=g.kd, armature=g.armature,
            effort_limit_sim=effort_limit,
        )
        for g in gs.ACTUATOR_GROUPS
    }


def robot_spawn(robot_dir: str | None, importer: str):
    """usd: our MJCF -> USD via mujoco-usd-converter (kit-less, default).
    mjcf: Isaac Lab's MjcfFileCfg (needs the Isaac Sim MJCF importer)."""
    if importer == "usd":
        return sim_utils.UsdFileCfg(
            usd_path=gs.export_robot_usd(ROBOT_OUT_DIR, robot_dir),
            # the converted USD keeps MuJoCo contype/conaffinity, but Newton's USD import enables
            # self-collision by default; robot.build has none (actuator_diff checks this)
            articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
            # no fix_root_link: the converter already joins the pelvis to the world (fixed)
        )
    if importer == "mjcf":
        return sim_utils.MjcfFileCfg(
            asset_path=gs.export_robot_mjcf(ROBOT_OUT_DIR, robot_dir),
            fix_base=True,               # pelvis fixed, as in robot.build
            self_collision=False,        # no robot self-collision
            import_physics_scene=False,
            collision_type="Convex Hull",
        )
    raise ValueError(f"importer must be usd or mjcf, got {importer!r}")


def robot_cfg(spawn, pelvis_z: float) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(gs.PELVIS_X, 0.0, pelvis_z),
            joint_pos=dict(gs.DEFAULT_POSE),   # other joints 0, as in robot.build
        ),
        actuators=robot_actuators(),
    )


@configclass
class TouchSceneCfg(InteractiveSceneCfg):
    # a static slab instead of GroundPlaneCfg, which downloads its USD from S3 (cluster nodes are offline)
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(size=(200.0, 200.0, 0.1), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.31, 0.33))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(intensity=2500.0))
    work_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkTable",
        spawn=sim_utils.CuboidCfg(
            size=(2 * gs.TABLE_SIZE[0], 2 * gs.TABLE_SIZE[1], gs.TABLE_H),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.30)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(gs.TABLE_X, 0.0, gs.TABLE_H / 2)),
    )
    top = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Top",
        spawn=sim_utils.CuboidCfg(
            size=tuple(2 * h for h in gs.TOP_HALF),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=gs.TOP_MASS),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.90)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(gs.TOP_POS[0], gs.TOP_POS[1], gs.TABLE_H + gs.TOP_HALF[2] + 1e-3), rot=TOP_ROT_XYZW),
    )
    robot: ArticulationCfg = None  # filled in TouchEnvCfg.__post_init__ (needs G1_SHARPA_DIR)


@configclass
class TouchEnvCfg(DirectRLEnvCfg):
    # control: 0.004 s physics x 5 = 50 Hz, 5 s episodes (env_touch.py)
    decimation = 5
    episode_length_s = 5.0
    action_scale = 0.5
    action_space = 61           # set from the robot in __post_init__
    observation_space = 226     # 3 * n_act + 43, set in __post_init__
    state_space = 0

    physics_dt = 0.004
    sim: SimulationCfg = SimulationCfg(
        dt=0.004,
        render_interval=5,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton", integrator="implicitfast", cone="pyramidal",
                njmax=448, nconmax=64,          # env_touch.py values for the no-thread scenes
                use_mujoco_contacts=True,
                save_to_mjcf=os.environ.get("FAD_SAVE_MJCF") or None,   # dump for actuator_diff
            ),
            num_substeps=1,
        ),
    )
    scene: TouchSceneCfg = TouchSceneCfg(num_envs=4096, env_spacing=3.0, replicate_physics=True)

    # task
    fingertips = ("thumb", "index", "middle", "ring", "pinky")
    top_half = gs.TOP_HALF
    top_center = (0.0, 0.0, 0.0)        # placeholder box: body origin at the box centre
    reset_joint_noise = 0.1             # rad, uniform
    reset_top_xy = 0.05                 # m, uniform
    reach_scale = 0.1                   # exp(-d / reach_scale)
    touch_dist = 0.01
    touch_weight = 1.0
    action_rate_weight = 0.005
    knock_dist = 0.25
    knock_up = -0.5                     # top z axis . world z above this = tipped > 60 deg

    robot_dir: str | None = None        # G1_SHARPA_DIR if None
    robot_importer: str = os.environ.get("FAD_ROBOT_IMPORTER", "usd")   # usd | mjcf

    def __post_init__(self):
        self.sim.dt = self.physics_dt
        self.sim.render_interval = self.decimation
        n = len(gs.reference_pd_table(self.robot_dir))
        self.action_space = n
        self.observation_space = 3 * n + 3 + 4 + 3 * 2 * (1 + len(self.fingertips))
        self.scene.robot = robot_cfg(robot_spawn(self.robot_dir, self.robot_importer), gs.pelvis_height(self.robot_dir))
