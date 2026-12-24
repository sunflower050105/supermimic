"""Go2 velocity reward and fall terms as pure torch functions.

The simulator's reward and termination managers (``go2.mdp``) and the
world-model env (``go2.wm_env``) both call these, so the policy is scored the
same way in simulation and in imagination. Every function is smooth where the
world model needs gradients and free of host syncs, so it can run inside
``torch.compile`` and the captured CUDA-graph policy update.

Quaternions are ``(w, x, y, z)``, the mjlab convention. The heading frame is
the yaw-only frame of the base: its x-axis is the base x-axis projected on the
ground plane.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from supermimic.go2.config import Go2RewardCfg


def _unit(like: torch.Tensor, index: int) -> torch.Tensor:
  """Unit vector along axis ``index``, batched like ``like[..., 0]``."""
  e = torch.zeros(*like.shape[:-1], 3, dtype=like.dtype, device=like.device)
  e[..., index] = 1.0
  return e


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """Rotate ``vec`` (..., 3) by the unit quaternion ``quat`` (..., 4)."""
  w = quat[..., :1]
  xyz = quat[..., 1:4]
  t = 2.0 * torch.linalg.cross(xyz, vec, dim=-1)
  return vec + w * t + torch.linalg.cross(xyz, t, dim=-1)


def heading_cos_sin(
  quat: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(cos, sin)`` of the base yaw, from the base x-axis projected on the ground.

  Smooth everywhere except a base pointing straight up or down, which the fall
  rule ends long before.
  """
  fwd = quat_apply(quat, _unit(quat, 0))
  norm = torch.sqrt(fwd[..., 0] ** 2 + fwd[..., 1] ** 2 + eps)
  return fwd[..., 0] / norm, fwd[..., 1] / norm


def world_to_heading(
  vec: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor
) -> torch.Tensor:
  """Express a world-frame vector in the heading frame (rotate by -yaw)."""
  x = cos_h * vec[..., 0] + sin_h * vec[..., 1]
  y = -sin_h * vec[..., 0] + cos_h * vec[..., 1]
  return torch.stack([x, y, vec[..., 2]], dim=-1)


# ---------------------------------------------------------------------------
# Reward terms (Table A.6), unweighted
# ---------------------------------------------------------------------------


def track_lin_vel(
  root_quat_w: torch.Tensor,
  root_lin_vel_w: torch.Tensor,
  command: torch.Tensor,
  std: float,
) -> torch.Tensor:
  """``exp(-||v_xy - v_cmd||^2 / std^2)``, with ``v_xy`` in the heading frame."""
  cos_h, sin_h = heading_cos_sin(root_quat_w)
  v = world_to_heading(root_lin_vel_w, cos_h, sin_h)
  err = ((v[..., :2] - command[..., :2]) ** 2).sum(-1)
  return torch.exp(-err / std**2)


def track_yaw_rate(
  root_ang_vel_w: torch.Tensor, command: torch.Tensor, scale: float
) -> torch.Tensor:
  """``exp(-(w_z - w_cmd)^2 / scale)``, with ``w_z`` the world yaw rate."""
  err = (root_ang_vel_w[..., 2] - command[..., 2]) ** 2
  return torch.exp(-err / scale)


def action_smoothness(action: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
  """``||a_t - a_{t-1}||^2`` on raw policy outputs."""
  return ((action - last_action) ** 2).sum(-1)


def joint_limit(
  joint_pos: torch.Tensor, soft_joint_pos_limits: torch.Tensor
) -> torch.Tensor:
  """Summed violation of the soft joint limits ``(..., J, 2)`` or ``(J, 2)``."""
  lo = soft_joint_pos_limits[..., 0]
  hi = soft_joint_pos_limits[..., 1]
  return ((lo - joint_pos).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)).sum(-1)


def sideways_lean(root_quat_w: torch.Tensor) -> torch.Tensor:
  """``sin^2`` of the sideways lean: the heading-frame y of the base z-axis."""
  cos_h, sin_h = heading_cos_sin(root_quat_w)
  z_axis = world_to_heading(
    quat_apply(root_quat_w, _unit(root_quat_w, 2)), cos_h, sin_h
  )
  return z_axis[..., 1] ** 2


def roll_pitch_rate(
  root_quat_w: torch.Tensor, root_ang_vel_w: torch.Tensor
) -> torch.Tensor:
  """``w_roll^2 + w_pitch^2`` in the heading frame."""
  cos_h, sin_h = heading_cos_sin(root_quat_w)
  w = world_to_heading(root_ang_vel_w, cos_h, sin_h)
  return (w[..., :2] ** 2).sum(-1)


def velocity_terms(
  root_quat_w: torch.Tensor,
  root_lin_vel_w: torch.Tensor,
  root_ang_vel_w: torch.Tensor,
  joint_pos: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  cfg: Go2RewardCfg,
) -> dict[str, torch.Tensor]:
  """Every unweighted term, keyed like ``Go2RewardCfg.weights``."""
  return {
    "track_lin_vel": track_lin_vel(
      root_quat_w, root_lin_vel_w, command, cfg.lin_vel_std
    ),
    "track_yaw_rate": track_yaw_rate(root_ang_vel_w, command, cfg.yaw_rate_scale),
    "action_smoothness": action_smoothness(action, last_action),
    "joint_limit": joint_limit(joint_pos, soft_joint_pos_limits),
    "sideways_lean": sideways_lean(root_quat_w),
    "roll_pitch_rate": roll_pitch_rate(root_quat_w, root_ang_vel_w),
  }


def weighted_reward(terms: dict[str, torch.Tensor], cfg: Go2RewardCfg) -> torch.Tensor:
  """``sum_i w_i * term_i`` (without the dt factor)."""
  weights = cfg.weights()
  return sum(weights[name] * terms[name] for name in weights)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Fall rule (Table A.6)
# ---------------------------------------------------------------------------


def fall_margin(
  root_height: torch.Tensor,
  gravity_b_z: torch.Tensor,
  min_root_height: float,
  max_tilt: float,
) -> torch.Tensor:
  """Normalized fall margin; ``> 1`` exactly when the hard fall rule fires.

  ``gravity_b_z`` is ``u_z``, the z of the unit gravity direction in the base
  frame (the projected gravity). The tilt part is ``(1 + u_z) / max_tilt``; the
  height part is ``2 - h / min_root_height``, which is 1 at the threshold and
  falls off linearly above it.
  """
  tilt = (1.0 + gravity_b_z) / max_tilt
  height = 2.0 - root_height / min_root_height
  return torch.maximum(tilt, height)


def height_above_feet(foot_rel_z: torch.Tensor, foot_radius: float) -> torch.Tensor:
  """Height of the base above its lowest sole: ``r - min_i z_i``.

  ``foot_rel_z`` (..., F) is the world-frame height of each foot centre relative
  to the base origin, ``r`` the foot radius. With a foot on flat ground this is
  the base height above the ground; on stairs it stays the height above where
  the robot stands, which a blind robot can know from its joints and IMU alone.
  """
  return foot_radius - foot_rel_z.amin(dim=-1)


def soft_fall_probability(margin: torch.Tensor, softness: float) -> torch.Tensor:
  """Differentiable termination probability ``d_hat`` for imagined rollouts."""
  return torch.sigmoid((margin - 1.0) / softness)
