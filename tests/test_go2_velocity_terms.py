"""Tests for the Go2 velocity reward and fall terms (pure torch)."""

from __future__ import annotations

import math

import pytest
import torch

from supermimic.go2 import velocity_terms as vt
from supermimic.go2.config import Go2RewardCfg, Go2TerminationCfg


def _yaw_quat(yaw: float) -> torch.Tensor:
  return torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])


def _roll_quat(roll: float) -> torch.Tensor:
  return torch.tensor([[math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0]])


def _pitch_quat(pitch: float) -> torch.Tensor:
  return torch.tensor([[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]])


IDENTITY = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


class TestFrames:
  def test_quat_apply_yaw_90(self):
    out = vt.quat_apply(_yaw_quat(math.pi / 2), torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.allclose(out, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-6)

  def test_heading_frame_follows_yaw(self):
    """A base yawed 90 deg moving along world +y moves forward in its heading frame."""
    cos_h, sin_h = vt.heading_cos_sin(_yaw_quat(math.pi / 2))
    v_h = vt.world_to_heading(torch.tensor([[0.0, 1.0, 0.0]]), cos_h, sin_h)
    assert torch.allclose(v_h, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6)

  def test_heading_ignores_roll(self):
    cos_h, sin_h = vt.heading_cos_sin(_roll_quat(0.4))
    assert cos_h.item() == pytest.approx(1.0, abs=1e-6)
    assert sin_h.item() == pytest.approx(0.0, abs=1e-6)


class TestRewardTerms:
  def test_perfect_tracking_scores_one(self):
    quat = _yaw_quat(math.pi / 2)
    lin_vel_w = torch.tensor([[0.0, 0.8, 0.0]])  # 0.8 m/s forward in heading frame
    command = torch.tensor([[0.8, 0.0, 0.3]])
    ang_vel_w = torch.tensor([[0.0, 0.0, 0.3]])
    assert vt.track_lin_vel(quat, lin_vel_w, command, 0.5).item() == pytest.approx(1.0)
    assert vt.track_yaw_rate(ang_vel_w, command, 0.5).item() == pytest.approx(1.0)

  def test_tracking_kernels_match_table_a6(self):
    command = torch.zeros(1, 3)
    lin = vt.track_lin_vel(IDENTITY, torch.tensor([[0.5, 0.0, 0.0]]), command, 0.5)
    yaw = vt.track_yaw_rate(torch.tensor([[0.0, 0.0, 0.5]]), command, 0.5)
    assert lin.item() == pytest.approx(math.exp(-1.0))  # 0.25 / 0.5^2
    assert yaw.item() == pytest.approx(math.exp(-0.5))  # 0.25 / 0.5

  def test_sideways_lean_counts_roll_not_pitch(self):
    assert vt.sideways_lean(_roll_quat(math.pi / 6)).item() == pytest.approx(0.25)
    assert vt.sideways_lean(_pitch_quat(math.pi / 6)).item() == pytest.approx(0.0, abs=1e-6)

  def test_roll_pitch_rate_in_heading_frame(self):
    ang_vel_w = torch.tensor([[1.0, 2.0, 3.0]])
    assert vt.roll_pitch_rate(IDENTITY, ang_vel_w).item() == pytest.approx(5.0)
    # Yawing the base only rotates the roll/pitch axes: the norm is unchanged.
    rotated = vt.roll_pitch_rate(_yaw_quat(0.7), ang_vel_w)
    assert rotated.item() == pytest.approx(5.0, rel=1e-5)

  def test_joint_limit_violation(self):
    limits = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]])
    q = torch.tensor([[1.5, -1.25]])
    assert vt.joint_limit(q, limits).item() == pytest.approx(0.75)
    # Per-env limits (E, J, 2), as the simulator stores them.
    assert vt.joint_limit(q, limits.unsqueeze(0)).item() == pytest.approx(0.75)

  def test_weighted_reward_ceiling(self):
    cfg = Go2RewardCfg()
    terms = {name: torch.zeros(1) for name in cfg.weights()}
    terms["track_lin_vel"] = torch.ones(1)
    terms["track_yaw_rate"] = torch.ones(1)
    assert vt.weighted_reward(terms, cfg).item() == pytest.approx(cfg.max_step_reward())
    assert cfg.max_step_reward() == pytest.approx(4.0)


class TestFallRule:
  cfg = Go2TerminationCfg()

  def _p(self, height: float, gravity_z: float) -> float:
    margin = vt.fall_margin(
      torch.tensor([height]),
      torch.tensor([gravity_z]),
      self.cfg.min_root_height,
      self.cfg.max_tilt,
    )
    return vt.soft_fall_probability(margin, 0.05).item()

  def test_standing_is_alive(self):
    assert self._p(0.28, -1.0) < 1e-6

  def test_upside_down_and_low_are_dead(self):
    assert self._p(0.28, 1.0) > 0.999
    assert self._p(0.02, -1.0) > 0.999

  def test_soft_rule_is_half_at_the_hard_threshold(self):
    assert self._p(self.cfg.min_root_height, -1.0) == pytest.approx(0.5, abs=1e-4)
    tilt_z = self.cfg.max_tilt - 1.0  # 1 + u_z == max_tilt
    assert self._p(0.28, tilt_z) == pytest.approx(0.5, abs=1e-4)

  def test_margin_has_gradient(self):
    height = torch.tensor([0.16], requires_grad=True)
    margin = vt.fall_margin(height, torch.tensor([-1.0]), 0.15, 0.7)
    vt.soft_fall_probability(margin, 0.05).sum().backward()
    assert height.grad is not None and height.grad.item() < 0.0
