"""Differentiable world-model env for Go2 velocity tracking.

The velocity counterpart of ``supermimic.envs.world_model_env.WorldModelEnv``:
a velocity command replaces the reference motion, the reward is Table A.6 and
termination is the soft fall rule, all computed from the predicted state with
the functions the simulator uses (``go2.velocity_terms``). The obs layout is
the one the learners and ``MultiEncoderAE`` expect: ``history``, ``critic`` and
one ``goal_velocity``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.go2.velocity_terms import (
  fall_margin,
  quat_apply,
  soft_fall_probability,
  velocity_terms,
  weighted_reward,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.gencoord_helpers import decompose_rep_state

if TYPE_CHECKING:
  from supermimic.go2.config import Go2CommandCfg, Go2VelocityTaskCfg
  from supermimic.go2.representation import Go2VelocityRepresentation
  from supermimic.models import Dynamics


def actor_goal(
  representation: Go2VelocityRepresentation,
  command: torch.Tensor,
  rep_state: torch.Tensor,
) -> torch.Tensor:
  """The actor's goal input: the command, then the height scan if the
  representation carries one (the privileged upper bound). The runner builds
  the collection goal with this too, from the simulator state."""
  if not representation.num_scan:
    return command
  return torch.cat([command, representation.scan(rep_state)], dim=-1)


class CommandSampler:
  """Uniform commands over the task ranges, zeroed with ``standing_prob``.

  Bounds live on the device so sampling stays capture-safe (no host copies).
  """

  def __init__(self, cfg: Go2CommandCfg, device: str | torch.device):
    self.lo = torch.tensor(
      [cfg.lin_vel_x[0], cfg.lin_vel_y[0], cfg.ang_vel_z[0]], device=device
    )
    self.hi = torch.tensor(
      [cfg.lin_vel_x[1], cfg.lin_vel_y[1], cfg.ang_vel_z[1]], device=device
    )
    self.standing_prob = cfg.standing_prob

  def sample(self, like: torch.Tensor) -> torch.Tensor:
    cmd = self.lo + torch.rand_like(like) * (self.hi - self.lo)
    standing = torch.rand_like(like[..., :1]) < self.standing_prob
    return torch.where(standing, torch.zeros_like(cmd), cmd)


class Go2VelocityWorldModelEnv:
  """Imagined Go2 rollouts for the policy update; holds state only after reset."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: Go2VelocityRepresentation,
    task: Go2VelocityTaskCfg,
    step_dt: float,
    history_length: int,
    termination_softness: float,
    command_relabel_prob: float = 0.0,
    device: str | torch.device = "cpu",
  ) -> None:
    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    if not 0.0 <= command_relabel_prob <= 1.0:
      raise ValueError(
        f"command_relabel_prob must be in [0, 1], got {command_relabel_prob}"
      )
    self.dynamics = dynamics
    self.representation = representation
    self.task = task
    self.dt = step_dt
    self.history_length = history_length
    self._softness = termination_softness
    self._relabel_prob = command_relabel_prob
    self._sampler = CommandSampler(task.command, device)
    # Per-step reward ceiling (dt-scaled), as WorldModelEnv defines it.
    self.max_step_reward = step_dt * task.reward.max_step_reward()

  def reset(self, batch: TensorDict) -> TensorDict:
    """Start imagined rollouts from replay states, each with its logged command.

    With ``command_relabel_prob > 0`` that share of rollouts gets a freshly
    sampled command instead; the dynamics never see the command, so any
    replay state is a valid start for any command.
    """
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    command = batch["command"]
    if self._relabel_prob > 0.0:
      relabel = torch.rand_like(command[..., :1]) < self._relabel_prob
      command = torch.where(relabel, self._sampler.sample(command), command)
    self.command = command
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one control step; score the post-step state as the simulator does."""
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    rewards, term_prob = self._reward_and_termination(actions)
    self.last_actions = actions

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()
    return self.get_observations(), rewards, term_prob

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self.command, self.sim_ctx], dim=-1)
    goal = actor_goal(self.representation, self.command, self.rep_state)
    return build_actor_obs_td({"velocity": goal}, history, critic)

  def _reward_and_termination(
    self, actions: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    base = self.representation.base(self.rep_state)
    z, g_b, v_b, w_b, qj, _ = decompose_rep_state(base)
    root_quat = self.aux_state[..., 3:7]
    terms = velocity_terms(
      root_quat,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      qj,
      self.representation._soft_joint_pos_limits,
      actions,
      self.last_actions,
      self.command,
      self.task.reward,
    )
    rewards = self.dt * weighted_reward(terms, self.task.reward)
    term = self.task.termination
    margin = fall_margin(z[..., 0], g_b[..., 2], term.min_root_height, term.max_tilt)
    return rewards, soft_fall_probability(margin, self._softness)

  def _synth_sensor(self) -> torch.Tensor:
    """The actor's noisy proprio, synthesized from the predicted state."""
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the logged predecessor window; clamp-padded slots share the oldest
    real frame's single noise realization (as ``WorldModelEnv`` does)."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)
