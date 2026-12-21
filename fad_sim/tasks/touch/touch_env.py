"""DirectRLEnv: touch the tabletop with either hand (port of g1_utter/env_touch.py).

  action  n joint position targets (waist 3, arms 14, fingers 44 on the real robot),
          target = home + action_scale * a, clipped to the joint range
  obs     joint pos (rel. home) + 0.1 * joint vel + top pos (rel. pelvis) + top quat (x, y, z, w)
          + 12 hand points (palm + 5 fingertips per hand, rel. pelvis) + last action
  reward  per hand: exp(-d / 0.1) + 1.0 * [d < 1 cm], d = distance from the hand's closest point
          to the tabletop box, averaged over hands, minus 0.005 * |a - a_prev|^2
  done    5 s time limit, or the top is knocked off (moved > 0.25 m or tipped > 60 deg), or NaN

Quaternions are (x, y, z, w) in Isaac Lab 3 (env_touch.py used MuJoCo's (w, x, y, z)).
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import sample_uniform

from fad_sim.scene import g1_sharpa as gs

from .touch_env_cfg import TouchEnvCfg


def quat_xyzw_to_mat(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).view(*q.shape[:-1], 3, 3)


def box_distance(points: torch.Tensor, pos: torch.Tensor, quat_xyzw: torch.Tensor,
                 half: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Distance from points (N, K, 3) to an oriented box (pose per row, half extents, centre offset)."""
    R = quat_xyzw_to_mat(quat_xyzw)                                     # N, 3, 3
    local = torch.einsum("nji,nkj->nki", R, points - pos.unsqueeze(1)) - center
    return torch.clamp(local.abs() - half, min=0.0).norm(dim=-1)        # N, K


class TouchEnv(DirectRLEnv):
    cfg: TouchEnvCfg

    def __init__(self, cfg: TouchEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        self.top = self.scene["top"]
        dev = self.device

        # actuated joints in ACTUATOR_GROUPS order is not needed: use every joint that has a group
        names = self.robot.joint_names
        self.act_ids = torch.tensor([i for i, n in enumerate(names) if gs.group_of(n)], device=dev)
        assert len(self.act_ids) == self.cfg.action_space, (len(self.act_ids), self.cfg.action_space)
        lim = self.robot.data.joint_pos_limits.torch[0]                  # n_joints, 2
        self.lo = lim[self.act_ids, 0].clone()
        self.hi = lim[self.act_ids, 1].clone()
        self.home = self.robot.data.default_joint_pos.torch[0, self.act_ids].clone()

        self.pelvis_id = self.robot.find_bodies("pelvis")[0][0]
        pts = []
        for side in ("left", "right"):
            pts.append(self._body(f"{side}_hand_C_MC"))
            for f in self.cfg.fingertips:
                pts.append(self._body(f"{side}_{f}_elastomer", f"{side}_{f}_DP"))
        self.pts = torch.tensor(pts, device=dev)
        self.top_half = torch.tensor(self.cfg.top_half, device=dev)
        self.top_center = torch.tensor(self.cfg.top_center, device=dev)

        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=dev)
        self.last_action = torch.zeros_like(self.actions)
        self.top0 = torch.zeros(self.num_envs, 3, device=dev)
        self.ep_sum = {k: torch.zeros(self.num_envs, device=dev) for k in ("reach", "touch", "rate")}

    def _body(self, *candidates: str) -> int:
        """First body that exists. Fixed-joint tips (elastomer) can be merged away by the importer."""
        for c in candidates:
            ids, _ = self.robot.find_bodies(c)
            if ids:
                return ids[0]
        raise KeyError(f"none of {candidates} in {self.robot.body_names}")

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clamp(-1.0, 1.0)
        self.targets = torch.clamp(self.home + self.cfg.action_scale * self.actions, self.lo, self.hi)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target_index(target=self.targets, joint_ids=self.act_ids)

    # ------------------------------------------------------------------ task
    def _hand_dist(self) -> torch.Tensor:
        p = self.robot.data.body_link_pos_w.torch[:, self.pts]                   # N, 12, 3
        pose = self.top.data.root_link_pose_w.torch                              # N, 7 (pos, xyzw)
        d = box_distance(p, pose[:, :3], pose[:, 3:7], self.top_half, self.top_center)
        return d.view(-1, 2, 1 + len(self.cfg.fingertips)).min(dim=-1).values  # N, 2

    def _get_observations(self) -> dict:
        jp = self.robot.data.joint_pos.torch[:, self.act_ids]
        jv = self.robot.data.joint_vel.torch[:, self.act_ids]
        pel = self.robot.data.body_link_pos_w.torch[:, self.pelvis_id]
        top = self.top.data.root_link_pose_w.torch
        hp = self.robot.data.body_link_pos_w.torch[:, self.pts] - pel.unsqueeze(1)
        obs = torch.cat([jp - self.home, 0.1 * jv, top[:, :3] - pel, top[:, 3:7],
                         hp.reshape(self.num_envs, -1), self.actions], dim=-1)
        obs = torch.nan_to_num(obs, 0.0, 10.0, -10.0).clamp(-10, 10)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        d = self._hand_dist()
        reach = torch.exp(-d / self.cfg.reach_scale).mean(-1)
        touch = (d < self.cfg.touch_dist).float().mean(-1)
        rate = ((self.actions - self.last_action) ** 2).sum(-1)
        self.last_action = self.actions.clone()
        rew = reach + self.cfg.touch_weight * touch - self.cfg.action_rate_weight * rate
        for k, v in (("reach", reach), ("touch", touch), ("rate", rate)):
            self.ep_sum[k] += v
        return torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        top = self.top.data.root_link_pose_w.torch
        up = quat_xyzw_to_mat(top[:, 3:7])[:, 2, 2]     # top z . world z (-1 when upside down)
        moved = (top[:, :3] - self.top0).norm(dim=-1) > self.cfg.knock_dist
        nan = ~torch.isfinite(self.robot.data.joint_pos.torch).all(-1)
        bad = moved | (up > self.cfg.knock_up) | nan
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return bad, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        if not torch.is_tensor(env_ids):
            env_ids = torch.tensor(env_ids, device=self.device)
        ran = env_ids[self.episode_length_buf[env_ids] > 0]     # skip the start-up reset
        if len(ran):
            L = self.episode_length_buf[ran].float()
            log = self.extras.setdefault("log", {})
            for k, v in self.ep_sum.items():
                log[f"Episode/{k}"] = (v[ran] / L).mean()
            log["Episode/top_knocked"] = self.reset_terminated[ran].float().mean()
        for v in self.ep_sum.values():
            v[env_ids] = 0.0
        super()._reset_idx(env_ids)
        n = len(env_ids)

        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        noise = sample_uniform(-self.cfg.reset_joint_noise, self.cfg.reset_joint_noise,
                               (n, len(self.act_ids)), self.device)
        q[:, self.act_ids] = torch.clamp(self.home + noise, self.lo, self.hi)
        qd = torch.zeros_like(q)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=q[:, self.act_ids], joint_ids=self.act_ids, env_ids=env_ids)

        pose = self.top.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += self.scene.env_origins[env_ids]
        pose[:, :2] += sample_uniform(-self.cfg.reset_top_xy, self.cfg.reset_top_xy, (n, 2), self.device)
        self.top.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.top.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
        self.top0[env_ids] = pose[:, :3]
        self.actions[env_ids] = 0.0
        self.last_action[env_ids] = 0.0
