"""Tests for the Go2 robot model and env config (needs mjlab + mujoco, no GPU)."""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

from supermimic.go2.config import Go2VelocityTaskCfg  # noqa: E402
from supermimic.go2.env_cfg import COMMAND_NAME, go2_velocity_env_cfg  # noqa: E402
from supermimic.go2.robot import (  # noqa: E402
  FOOT_RADIUS,
  FOOT_GEOM_NAMES,
  FOOT_SITE_NAMES,
  FULL_COLLISION,
  GO2_ACTION_SCALE,
  get_spec,
)


def test_action_scale_follows_paper_rule():
  assert GO2_ACTION_SCALE[".*_hip_joint"] == pytest.approx(0.25 * 23.5 / 20.0)
  assert GO2_ACTION_SCALE[".*_thigh_joint"] == pytest.approx(0.25 * 23.5 / 20.0)
  assert GO2_ACTION_SCALE[".*_calf_joint"] == pytest.approx(0.25 * 45.0 / 40.0)


def test_collision_cfg_applies_to_the_go2_spec():
  spec = get_spec()
  FULL_COLLISION.edit_spec(spec)
  model = spec.compile()
  for gid in range(model.ngeom):
    name = model.geom(gid).name
    if not name.endswith("_collision"):
      continue
    is_foot = name in FOOT_GEOM_NAMES
    assert model.geom_priority[gid] == (1 if is_foot else 0), name
    assert model.geom_condim[gid] == (3 if is_foot else 1), name


def test_default_pose_standing_height_clears_fall_threshold():
  model = get_spec().compile()
  data = mujoco.MjData(model)
  data.qpos[:3] = (0.0, 0.0, 0.5)
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  for j in range(model.njnt):
    name = model.joint(j).name
    adr = model.jnt_qposadr[j]
    if name.endswith("thigh_joint"):
      data.qpos[adr] = 0.9
    elif name.endswith("calf_joint"):
      data.qpos[adr] = -1.8
    elif name.endswith("R_hip_joint"):
      data.qpos[adr] = -0.1
    elif name.endswith("L_hip_joint"):
      data.qpos[adr] = 0.1
  mujoco.mj_kinematics(model, data)
  lowest_foot = min(data.site(name).xpos[2] for name in FOOT_SITE_NAMES)
  standing_height = 0.5 - lowest_foot + FOOT_RADIUS
  assert 0.25 < standing_height < 0.32
  assert Go2VelocityTaskCfg().termination.min_root_height < standing_height


def test_env_cfg_follows_paper_setup():
  task = Go2VelocityTaskCfg()
  cfg = go2_velocity_env_cfg(task)

  assert {"actor", "full_state", "goal"} <= set(cfg.observations)
  assert list(cfg.rewards) == list(task.reward.weights())
  for name, weight in task.reward.weights().items():
    assert cfg.rewards[name].weight == weight
  assert set(cfg.terminations) == {"time_out", "fall"}

  assert "push_robot" not in cfg.events
  assert cfg.events["foot_friction"].params["ranges"] == task.domain_rand.foot_friction
  assert cfg.events["encoder_bias"].params["bias_range"] == task.domain_rand.encoder_bias

  command = cfg.commands[COMMAND_NAME]
  assert command.heading_command is False
  assert command.ranges.heading is None
  assert command.resampling_time_range == (5.0, 5.0)
  assert command.rel_standing_envs == pytest.approx(0.1)
  assert command.ranges.lin_vel_x == task.command.lin_vel_x
