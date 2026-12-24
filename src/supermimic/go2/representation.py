"""Generalized-coordinate world-model state for the Go2 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply

from supermimic.go2 import velocity_terms as vt
from supermimic.go2.robot import FOOT_RADIUS, FOOT_SITE_NAMES
from supermimic.go2.terrain import (
  TerrainHeightMap,
  height_scan,
  heightmap_for,
  scan_offsets,
)
from supermimic.representations import GenCoordRepresentation
from supermimic.utils.gencoord_helpers import (
  decompose_rep_state,
  infer_num_joints_from_state_dim,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.go2.config import Go2StairsCfg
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

  num_scan: int = 0
  """Height-scan channels at the end of the rep state (none here)."""

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__(num_joints, default_joint_pos)
    self._encoder_bias: tuple[slice, SimContext] | None = None

  def base(self, rep_state: torch.Tensor) -> torch.Tensor:
    """The gencoord channels ``[z, g_b, v_b, w_b, qj, vj]`` of ``rep_state``."""
    return rep_state

  def scan(self, rep_state: torch.Tensor) -> torch.Tensor:
    """The height-scan channels of ``rep_state`` (empty without a scan)."""
    return rep_state[..., rep_state.shape[-1] - self.num_scan :]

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


class FootKinematics:
  """Height of each foot centre relative to the base origin, from the base
  orientation and the joints: mjlab's differentiable forward kinematics to the
  feet's parent bodies, then each foot site's fixed offset."""

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    body_ids: torch.Tensor,
    joint_q_adr: torch.Tensor,
    foot_site_ids: list[int],
    device: str | torch.device = "cpu",
  ):
    body_ids = torch.as_tensor(body_ids)
    rows = [
      int(torch.nonzero(body_ids == int(mj_model.site_bodyid[s]))[0, 0])
      for s in foot_site_ids
    ]
    self.fk = ForwardKinematics(
      mj_model,
      body_ids,
      torch.as_tensor(joint_q_adr),
      torch.tensor(rows),
      device=device,
    )
    offsets = np.stack([mj_model.site_pos[s] for s in foot_site_ids])
    self.offsets = torch.as_tensor(offsets, dtype=torch.float32, device=device)

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> FootKinematics:
    robot = env.scene["robot"]
    sites = [
      int(robot.indexing.site_ids[robot.site_names.index(n)]) for n in FOOT_SITE_NAMES
    ]
    return cls(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      sites,
      device=env.device,
    )

  def relative_z(
    self, root_quat: torch.Tensor, joint_pos: torch.Tensor
  ) -> torch.Tensor:
    """World-frame z of each foot centre minus the base z, ``(..., F)``."""
    zeros = torch.zeros_like(root_quat[..., :3])
    pos, quat, _, _ = self.fk(
      zeros, root_quat, joint_pos, zeros, zeros, torch.zeros_like(joint_pos)
    )
    feet = pos + quat_apply(quat, self.offsets.expand_as(pos))
    return feet[..., 2]


class Go2TerrainRepresentation(Go2VelocityRepresentation):
  """``Go2VelocityRepresentation`` for uneven ground.

  1. ``z`` is the base height above its lowest sole (``velocity_terms.
     height_above_feet``), not above the env origin. On stairs the origin
     height says nothing about the ground underfoot; the height above the feet
     is what a blind robot knows, from its joints and IMU. It follows from
     ``g_b`` and ``qj``, so it is derived after each prediction like ``g_b``.
     The fall rule reads it, as the simulator's ``fall_above_feet`` does.
  2. With a height map (the privileged upper bound), ``num_scan`` scan channels
     follow the gencoord channels: the base height above the ground at a
     yaw-aligned grid around the base, read from the known terrain at the
     (imagined) base pose. The dynamics and the critic see them as state; the
     actor gets them with its command (``Go2VelocityWorldModelEnv``). They are
     derived, never predicted or scored.

  The full state's root position must be in the world frame (not relative to
  the env origin) for the scan to find the terrain.
  """

  def __init__(
    self,
    num_joints: int,
    default_joint_pos: torch.Tensor,
    scan_points: torch.Tensor | None = None,
    heightmap_resolution: float = 0.02,
  ):
    super().__init__(num_joints, default_joint_pos)
    self.base_rep_dim = self.rep_state_dim
    self.num_scan = 0 if scan_points is None else len(scan_points)
    self.rep_state_dim += self.num_scan
    if scan_points is not None:
      self.register_buffer("_scan_points", scan_points, persistent=False)
    self.heightmap_resolution = heightmap_resolution
    self._feet: FootKinematics | None = None
    self._heightmap: TerrainHeightMap | None = None

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    super().bind(env, sim_context)
    heightmap = heightmap_for(env, self.heightmap_resolution) if self.num_scan else None
    self.configure_terrain(FootKinematics.from_env(env), heightmap)

  def configure_terrain(
    self, feet: FootKinematics, heightmap: TerrainHeightMap | None = None
  ) -> None:
    """Env-free half of ``bind`` (tests call it directly)."""
    if self.num_scan and heightmap is None:
      raise ValueError("a representation with scan channels needs a height map")
    self._feet, self._heightmap = feet, heightmap

  def base(self, rep_state: torch.Tensor) -> torch.Tensor:
    return rep_state[..., : self.base_rep_dim]

  def height_above_feet(
    self, root_quat: torch.Tensor, qj: torch.Tensor
  ) -> torch.Tensor:
    assert self._feet is not None, "bind or configure_terrain first"
    return vt.height_above_feet(self._feet.relative_z(root_quat, qj), FOOT_RADIUS)

  def _terrain_rep(self, base: torch.Tensor, aux_state: torch.Tensor) -> torch.Tensor:
    """Swap ``z`` for the height above the feet and append the scan."""
    _, _, _, _, qj, _ = decompose_rep_state(base)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    parts = [self.height_above_feet(root_quat, qj).unsqueeze(-1), base[..., 1:]]
    if self.num_scan:
      assert self._heightmap is not None
      parts.append(height_scan(self._heightmap, root_pos, root_quat, self._scan_points))
    return torch.cat(parts, dim=-1)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    return self._terrain_rep(super().represent(full_state), full_state[..., :7])

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    next_aux, next_base = super().apply_prediction(
      aux_state, self.base(curr_rep_state), prediction, dt
    )
    return next_aux, self._terrain_rep(next_base, next_aux)

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    # The rep z is not a world height here: keep the integrated root position.
    full = super().reconstruct_full_state(aux_state, self.base(rep_state))
    return torch.cat([aux_state[..., :3], full[..., 3:]], dim=-1)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    return super().loss_blocks(self.base(rep_state), aux_state)

  def world_frame_bodies(self, aux_state: torch.Tensor, rep_state: torch.Tensor):
    return super().world_frame_bodies(aux_state, self.base(rep_state))

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    return super().joint_state(self.base(rep_state))

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    return super().compute_wm_obs(self.base(rep_state), aux_state, joint_state, sim_ctx)


def make_go2_representation(
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  stairs: Go2StairsCfg | None = None,
) -> Go2VelocityRepresentation:
  """``representations.create_representation`` for this class, proprio actor.

  ``stairs`` switches to ``Go2TerrainRepresentation``, with scan channels when
  ``stairs.height_scan`` is set.
  """
  num_joints = infer_num_joints_from_state_dim(full_state_dim)
  if stairs is None:
    rep = Go2VelocityRepresentation(num_joints, default_joint_pos)
  else:
    points = None
    if stairs.height_scan:
      points = scan_offsets(
        stairs.scan_size, stairs.scan_resolution, device=default_joint_pos.device
      )
    rep = Go2TerrainRepresentation(
      num_joints, default_joint_pos, points, stairs.heightmap_resolution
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
