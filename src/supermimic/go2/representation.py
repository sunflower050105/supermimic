"""Generalized-coordinate world-model state for the Go2 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supermimic.representations import GenCoordRepresentation
from supermimic.utils.gencoord_helpers import infer_num_joints_from_state_dim

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.sim_context import SimContext


class Go2VelocityRepresentation(GenCoordRepresentation):
  """Released ``GenCoordRepresentation`` with two velocity-task changes.

  1. ``bind`` skips the motion-clip forward kinematics: the released bind reads
     it from the motion command, which this task has none of, and the velocity
     reward needs only root quantities.
  2. The imagined sensor carries the encoder bias. The simulator's actor obs is
     ``joint_pos_rel(biased=True)``, i.e. ``joint_pos_biased - q0``; the
     released gencoord ``compute_wm_obs`` returns the unbiased ``q - q0``, so its
     imagined observations miss the calibration offset the real ones carry.
     The released maxcoord path adds it from the sim context; this does too.
  """

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__(num_joints, default_joint_pos)
    self._encoder_bias: tuple[slice, SimContext] | None = None

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    self.configure(env.scene["robot"].data.soft_joint_pos_limits[0], sim_context)

  def configure(
    self, soft_joint_pos_limits: torch.Tensor, sim_context: SimContext
  ) -> None:
    """Env-free half of ``bind`` (tests call it directly)."""
    self._soft_joint_pos_limits = soft_joint_pos_limits
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    obs = super().compute_wm_obs(rep_state, aux_state, joint_state, sim_ctx)
    if self._encoder_bias is None:
      return obs
    columns, sim_context = self._encoder_bias
    bias = sim_context.denormalize(sim_ctx, columns)
    n = self.num_joints
    # Layout [g_b(3), w_b(3), q - q0 (N), qd (N)].
    return torch.cat([obs[..., :6], obs[..., 6 : 6 + n] + bias, obs[..., 6 + n :]], -1)


def make_go2_representation(
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
) -> Go2VelocityRepresentation:
  """``representations.create_representation`` for this class, proprio actor."""
  rep = Go2VelocityRepresentation(
    infer_num_joints_from_state_dim(full_state_dim), default_joint_pos
  )
  rep.actor_obs_mode = "proprio"
  rep.register_buffer(
    "_proprio_noise_bounds",
    rep.proprio_noise_bounds(num_actions, default_joint_pos.device),
    persistent=False,
  )
  rep.dt = dt
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  return rep
