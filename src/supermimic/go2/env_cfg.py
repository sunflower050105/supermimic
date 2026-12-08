"""Go2 flat-ground velocity-tracking env for SuperMimic.

Built from mjlab's velocity task factory, as mjlab's own Go1 flat config is,
then narrowed to what SuperMimic needs:

- scene: the Go2 on a plane, no terrain sensors (the paper trains on flat ground);
- observations: ``actor`` (the deployable sensor proprio of Table A.1, noise added
  by the representation, not the obs manager), ``full_state`` (gencoord state for
  the world model and replay buffer), ``goal`` (the velocity command), and a
  privileged ``critic`` group kept for a PPO baseline on the same env;
- events: resets plus the Table A.3 randomization (foot friction, encoder bias,
  base CoM); no pushes, which a deterministic world model cannot predict;
- rewards / terminations: Table A.6, through ``go2.mdp``;
- commands: Appendix G sampling with Go2-sized ranges.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from supermimic.go2 import mdp as go2_mdp
from supermimic.go2.config import Go2VelocityTaskCfg
from supermimic.go2.robot import (
  BASE_BODY_NAME,
  FOOT_GEOM_NAMES,
  GO2_ACTION_SCALE,
  get_go2_robot_cfg,
)
from supermimic.tasks.env_cfgs import (
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)

COMMAND_NAME = "twist"
_KEPT_EVENTS = (
  "reset_base",
  "reset_robot_joints",
  "foot_friction",
  "encoder_bias",
  "base_com",
)


def _full_state_group() -> ObservationGroupCfg:
  """Gencoord full state ``[root_pos, root_quat, q, v_root, w_root, qd]`` (world frame)."""
  return ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _goal_group() -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(
        func=envs_mdp.generated_commands, params={"command_name": COMMAND_NAME}
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _critic_group() -> ObservationGroupCfg:
  """Noise-free privileged obs. Unused by SuperMimic (its critic reads the world-
  model state); kept so a PPO baseline can run on this exact env."""
  return ObservationGroupCfg(
    terms={
      "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
      "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
      ),
      "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel),
      "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel),
      "actions": ObservationTermCfg(func=envs_mdp.last_action),
      "command": ObservationTermCfg(
        func=envs_mdp.generated_commands, params={"command_name": COMMAND_NAME}
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def go2_velocity_env_cfg(
  task: Go2VelocityTaskCfg | None = None, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """The Go2 velocity env; ``task`` is shared with the world-model env."""
  task = task if task is not None else Go2VelocityTaskCfg()
  cfg = make_velocity_env_cfg()

  # Scene: flat plane, no terrain or contact sensors (as mjlab's Go1 flat cfg).
  cfg.scene.entities = {"robot": get_go2_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = ()
  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None
  cfg.curriculum = {}
  cfg.metrics = {}
  cfg.episode_length_s = task.episode_length_s

  # Actions: q_sp = alpha * a + q0 with the paper's per-joint alpha.
  cfg.actions["joint_pos"].scale = dict(GO2_ACTION_SCALE)

  # Commands: Appendix G, body-yaw commands without heading control.
  cmd_cfg = task.command
  command = cfg.commands[COMMAND_NAME]
  command.resampling_time_range = (cmd_cfg.resampling_time_s, cmd_cfg.resampling_time_s)
  command.heading_command = False
  command.rel_heading_envs = 0.0
  command.rel_forward_envs = 0.0
  command.rel_standing_envs = cmd_cfg.standing_prob
  command.ranges.lin_vel_x = cmd_cfg.lin_vel_x
  command.ranges.lin_vel_y = cmd_cfg.lin_vel_y
  command.ranges.ang_vel_z = cmd_cfg.ang_vel_z
  command.ranges.heading = None  # mjlab rejects a heading range without heading control

  # Observations.
  cfg.observations = {
    "actor": _sensor_actor_group(),
    "critic": _critic_group(),
    "full_state": _full_state_group(),
    "goal": _goal_group(),
  }

  # Events: resets + Table A.3 randomization; pushes dropped.
  dr = task.domain_rand
  events = cfg.events
  events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
  events["foot_friction"].params["ranges"] = dr.foot_friction
  events["encoder_bias"].params["bias_range"] = dr.encoder_bias
  events["base_com"].params["asset_cfg"].body_names = (BASE_BODY_NAME,)
  events["base_com"].params["ranges"] = {
    0: dr.base_com_x,
    1: dr.base_com_y,
    2: dr.base_com_z,
  }
  cfg.events = {name: events[name] for name in _KEPT_EVENTS}

  # Rewards: Table A.6.
  r = task.reward
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(
      func=go2_mdp.track_lin_vel,
      weight=r.lin_vel_weight,
      params={"command_name": COMMAND_NAME, "std": r.lin_vel_std},
    ),
    "track_yaw_rate": RewardTermCfg(
      func=go2_mdp.track_yaw_rate,
      weight=r.yaw_rate_weight,
      params={"command_name": COMMAND_NAME, "scale": r.yaw_rate_scale},
    ),
    "action_smoothness": RewardTermCfg(
      func=go2_mdp.action_smoothness, weight=r.action_smoothness_weight, params={}
    ),
    "joint_limit": RewardTermCfg(
      func=go2_mdp.joint_limit, weight=r.joint_limit_weight, params={}
    ),
    "sideways_lean": RewardTermCfg(
      func=go2_mdp.sideways_lean, weight=r.sideways_lean_weight, params={}
    ),
    "roll_pitch_rate": RewardTermCfg(
      func=go2_mdp.roll_pitch_rate, weight=r.roll_pitch_rate_weight, params={}
    ),
  }
  assert list(cfg.rewards) == list(r.weights()), "keep sim and WM reward in sync"

  # Terminations: time-out + Table A.6 fall rule.
  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "fall": TerminationTermCfg(
      func=go2_mdp.fall,
      params={
        "min_root_height": task.termination.min_root_height,
        "max_tilt": task.termination.max_tilt,
      },
    ),
  }

  cfg.viewer.body_name = BASE_BODY_NAME
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  if play:
    cfg.episode_length_s = int(1e9)

  return cfg
