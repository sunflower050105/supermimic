"""mjlab reward and termination terms for the Go2 velocity task.

Each term reads the simulator state and calls the same pure function in
``go2.velocity_terms`` that the world-model env calls on predicted states.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg

from supermimic.go2 import velocity_terms as vt

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def track_lin_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  command = envs_mdp.generated_commands(env, command_name=command_name)
  return vt.track_lin_vel(data.root_link_quat_w, data.root_link_lin_vel_w, command, std)


def track_yaw_rate(
  env: ManagerBasedRlEnv,
  command_name: str,
  scale: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  command = envs_mdp.generated_commands(env, command_name=command_name)
  return vt.track_yaw_rate(data.root_link_ang_vel_w, command, scale)


def action_smoothness(env: ManagerBasedRlEnv) -> torch.Tensor:
  return vt.action_smoothness(env.action_manager.action, env.action_manager.prev_action)


def joint_limit(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  return vt.joint_limit(data.joint_pos, data.soft_joint_pos_limits)


def sideways_lean(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  return vt.sideways_lean(env.scene[asset_cfg.name].data.root_link_quat_w)


def roll_pitch_rate(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  return vt.roll_pitch_rate(data.root_link_quat_w, data.root_link_ang_vel_w)


def fall(
  env: ManagerBasedRlEnv,
  min_root_height: float,
  max_tilt: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Hard fall rule; the world model uses the same margin through a sigmoid."""
  data = env.scene[asset_cfg.name].data
  height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  margin = vt.fall_margin(
    height, data.projected_gravity_b[:, 2], min_root_height, max_tilt
  )
  return margin > 1.0
