"""Tests for the Go2 world-model env, representation and velocity actor."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from supermimic.go2.config import Go2VelocityTaskCfg
from supermimic.go2.representation import make_go2_representation
from supermimic.go2.wm_env import CommandSampler, Go2VelocityWorldModelEnv
from supermimic.models import Dynamics, MultiEncoderAE
from supermimic.sim_context import EncoderBiasSpec, FootFrictionSpec, SimContext
from supermimic.tasks.task_spec import TaskSpec

NUM_JOINTS = 12
FULL_STATE_DIM = 13 + 2 * NUM_JOINTS
SENSOR_DIM = 3 + 3 + 3 * NUM_JOINTS
BATCH = 6
DT = 0.02


def _sim_context() -> SimContext:
  bias = EncoderBiasSpec()
  bias.dim = NUM_JOINTS
  return SimContext(
    [FootFrictionSpec(), bias], [(0.3, 1.2)] + [(-0.01, 0.01)] * NUM_JOINTS
  )


def _representation(ctx: SimContext):
  rep = make_go2_representation(
    FULL_STATE_DIM, NUM_JOINTS, DT, 4, torch.zeros(NUM_JOINTS)
  )
  limits = torch.tensor([[-2.0, 2.0]] * NUM_JOINTS)
  rep.configure(limits, ctx)
  return rep


def _full_state(batch: int) -> torch.Tensor:
  state = torch.zeros(batch, FULL_STATE_DIM)
  state[:, 2] = 0.28  # standing height
  state[:, 3] = 1.0  # identity quaternion
  state[:, 7 : 7 + NUM_JOINTS] = 0.1 * torch.randn(batch, NUM_JOINTS)
  state[:, 7 + NUM_JOINTS : 13 + NUM_JOINTS] = 0.1 * torch.randn(batch, 6)
  return state


def _batch(ctx: SimContext, history_length: int = 1) -> TensorDict:
  data = {
    "state": _full_state(BATCH),
    "prev_action": torch.zeros(BATCH, NUM_JOINTS),
    "sim_ctx": torch.zeros(BATCH, ctx.output_dim),
    "command": torch.tensor([[0.5, 0.0, 0.2]]).repeat(BATCH, 1),
  }
  if history_length > 1:
    data["sensor_window"] = torch.randn(BATCH, history_length, SENSOR_DIM)
    data["pad_mask"] = torch.zeros(BATCH, history_length, dtype=torch.bool)
  return TensorDict(data, batch_size=[BATCH])


def _env(history_length: int = 1, relabel: float = 0.0) -> Go2VelocityWorldModelEnv:
  ctx = _sim_context()
  rep = _representation(ctx)
  dynamics = Dynamics(
    rep,
    NUM_JOINTS,
    ctx.output_dim,
    torch.full((NUM_JOINTS,), 0.29),
    torch.zeros(NUM_JOINTS),
    hidden_dims=(64,),
  )
  dynamics.eval()  # as the policy learner holds it during imagination
  return Go2VelocityWorldModelEnv(
    dynamics, rep, Go2VelocityTaskCfg(), DT, history_length, 0.05, relabel
  )


class TestRepresentation:
  def test_sensor_layout_matches_actor_group(self):
    rep = _representation(_sim_context())
    assert rep.proprio_obs_dim(NUM_JOINTS) == SENSOR_DIM
    assert rep.rep_state_dim == 10 + 2 * NUM_JOINTS

  def test_imagined_sensor_carries_encoder_bias(self):
    ctx = _sim_context()
    rep = _representation(ctx)
    full = _full_state(BATCH)
    rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
    joint_state = rep.joint_state(rep_state)
    ctx_zero = torch.zeros(BATCH, ctx.output_dim)
    ctx_bias = ctx_zero.clone()
    ctx_bias[:, ctx.find("encoder_bias")] = 1.0  # normalized +1 = +0.01 rad
    base = rep.compute_wm_obs(rep_state, aux, joint_state, ctx_zero)
    biased = rep.compute_wm_obs(rep_state, aux, joint_state, ctx_bias)
    diff = biased - base
    assert torch.allclose(diff[:, 6 : 6 + NUM_JOINTS], torch.full((BATCH, NUM_JOINTS), 0.01))
    assert torch.allclose(diff[:, :6], torch.zeros(BATCH, 6))
    assert torch.allclose(diff[:, 6 + NUM_JOINTS :], torch.zeros(BATCH, NUM_JOINTS))


class TestWorldModelEnv:
  def test_obs_keys_and_shapes(self):
    env = _env()
    ctx_dim = _sim_context().output_dim
    obs = env.reset(_batch(_sim_context()))
    assert obs["history"].shape == (BATCH, 1, SENSOR_DIM)
    assert obs["goal_velocity"].shape == (BATCH, 3)
    assert obs["critic"].shape == (BATCH, 10 + 2 * NUM_JOINTS + 3 + ctx_dim)
    obs, reward, term_prob = env.step(torch.zeros(BATCH, NUM_JOINTS))
    assert reward.shape == (BATCH,) and term_prob.shape == (BATCH,)
    assert torch.isfinite(reward).all() and torch.isfinite(term_prob).all()
    assert (reward <= env.max_step_reward + 1e-6).all()

  def test_history_ring(self):
    env = _env(history_length=4)
    old = env.reset(_batch(_sim_context(), history_length=4))
    assert old["history"].shape == (BATCH, 4, SENSOR_DIM)
    new = env.step(torch.zeros(BATCH, NUM_JOINTS))[0]
    assert torch.allclose(new["history"][:, :-1], old["history"][:, 1:])

  def test_return_gradient_reaches_every_action(self):
    """BPTT: the imagined return is differentiable w.r.t. each action."""
    env = _env()
    env.reset(_batch(_sim_context()))
    actions = [torch.zeros(BATCH, NUM_JOINTS, requires_grad=True) for _ in range(3)]
    total, survival = 0.0, 1.0
    for a in actions:
      _, reward, term_prob = env.step(a)
      total = total + survival * reward
      survival = survival * (1 - term_prob)
    total.sum().backward()
    for a in actions:
      assert a.grad is not None and torch.isfinite(a.grad).all()
    assert actions[0].grad.abs().sum() > 0

  def test_logged_command_kept_without_relabel(self):
    env = _env(relabel=0.0)
    obs = env.reset(_batch(_sim_context()))
    assert torch.equal(obs["goal_velocity"], _batch(_sim_context())["command"])

  def test_relabel_draws_in_range(self):
    cfg = Go2VelocityTaskCfg().command
    sampler = CommandSampler(cfg, "cpu")
    cmd = sampler.sample(torch.zeros(4096, 3))
    assert (cmd >= sampler.lo).all() and (cmd <= sampler.hi).all()
    standing = (cmd == 0).all(-1).float().mean().item()
    assert standing == pytest.approx(cfg.standing_prob, abs=0.03)


class TestVelocityActor:
  def test_encoder_widths_and_forward(self):
    spec = TaskSpec(name="velocity", goal_dim=3, extract_training_goal=lambda *a: None)
    actor = MultiEncoderAE(
      obs_dim=SENSOR_DIM,
      action_dim=NUM_JOINTS,
      task_specs=[spec],
      slot_mix={"velocity": 1.0},
      latent_dim=32,
      hidden_dims=(64, 32),
      latent_bc_weight=0.0,
      history_length=2,
      encoder_hidden_dims=(16,),
    )
    assert actor.encoders["velocity"][0].out_features == 16
    assert actor.decoder[0].out_features == 64
    td = TensorDict(
      {
        "history": torch.randn(BATCH, 2, SENSOR_DIM),
        "goal_velocity": torch.randn(BATCH, 3),
      },
      batch_size=[BATCH],
    )
    assert actor(td).shape == (BATCH, NUM_JOINTS)
