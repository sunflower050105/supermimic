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

With a ``Go2StairsTaskCfg`` the same env stands on up and down pyramid stairs
(``go2.terrain``) with mjlab's terrain curriculum; see ``_apply_stairs``.
``go2_ppo_env_cfg`` swaps in the observation groups of the PPO baseline.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg

from supermimic.go2 import mdp as go2_mdp
from supermimic.go2.config import Go2StairsCfg, Go2VelocityTaskCfg
from supermimic.go2.robot import (
  BASE_BODY_NAME,
  FOOT_GEOM_NAMES,
  FOOT_SITE_NAMES,
  GO2_ACTION_SCALE,
  get_go2_robot_cfg,
)
from supermimic.go2.terrain import stairs_terrain_cfg
from supermimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supermimic.tasks.env_cfgs import (
  _make_asset_obs_fn,
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)

root_pos_w = _make_asset_obs_fn("root_link_pos_w")
"""World-frame root position; on terrain the scan needs it to find the ground."""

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
  base_terminations, base_curriculum = cfg.terminations, cfg.curriculum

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

  stairs = getattr(task, "stairs", None)
  if stairs is not None:
    _apply_stairs(cfg, task, stairs, base_terminations, base_curriculum)

  cfg.viewer.body_name = BASE_BODY_NAME
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  if play:
    cfg.episode_length_s = int(1e9)

  return cfg


def _apply_stairs(
  cfg: ManagerBasedRlEnvCfg,
  task: Go2VelocityTaskCfg,
  stairs: Go2StairsCfg,
  base_terminations: dict,
  base_curriculum: dict,
) -> None:
  """Put the flat env on stairs. Only the ground-dependent parts change:

  - scene: ``go2.terrain`` stairs with mjlab's terrain curriculum
    (``terrain_levels_vel``: promoted after walking half a tile, i.e. off the
    staircase; demoted after covering less than half the commanded distance);
  - full state: world-frame root position, so the scan can find the ground;
  - fall rule: the Table A.6 rule with the base height above the lowest sole
    (``go2_mdp.fall_above_feet``), plus mjlab's out-of-bounds truncation;
  - critic group: a privileged height scan, for the PPO baseline's critic.

  The reward, commands, randomization and the actor's observations are the
  flat task's.
  """
  terrain = cfg.scene.terrain
  assert terrain is not None
  terrain.terrain_type = "generator"
  terrain.terrain_generator = stairs_terrain_cfg(stairs)
  terrain.max_init_terrain_level = stairs.max_init_level
  cfg.sim.njmax = 500  # more simultaneous contacts on step edges than on a plane

  cfg.observations["full_state"].terms["root_pos"] = ObservationTermCfg(func=root_pos_w)
  cfg.observations["critic"].terms["terrain_scan"] = ObservationTermCfg(
    func=go2_mdp.terrain_scan,
    params={
      "size": stairs.scan_size,
      "resolution": stairs.scan_resolution,
      "heightmap_resolution": stairs.heightmap_resolution,
    },
  )

  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "fall": TerminationTermCfg(
      func=go2_mdp.fall_above_feet,
      params={
        "min_root_height": task.termination.min_root_height,
        "max_tilt": task.termination.max_tilt,
        "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES),
      },
    ),
    "out_of_terrain_bounds": base_terminations["out_of_terrain_bounds"],
  }
  cfg.curriculum = {"terrain_levels": base_curriculum["terrain_levels"]}
  cfg.curriculum["terrain_levels"].params["command_name"] = COMMAND_NAME


PPO_HISTORY_LENGTH = 10
"""The SuperMimic actor's history (``Go2VelocityRunnerCfg.history_length``)."""


def _ppo_actor_group(history_length: int = PPO_HISTORY_LENGTH) -> ObservationGroupCfg:
  """The SuperMimic actor's input for PPO: the same five proprio terms, with the
  same uniform noise (``PROPRIO_NOISE_HALF_WIDTHS``) and history, plus the
  command. Here the obs manager adds the noise; SuperMimic adds it itself so
  imagination shares it."""
  terms: dict[str, ObservationTermCfg] = {}
  for name, term in _sensor_actor_group().terms.items():
    half = PROPRIO_NOISE_HALF_WIDTHS[name]
    terms[name] = ObservationTermCfg(
      func=term.func,
      params=dict(term.params),
      noise=UniformNoiseCfg(n_min=-half, n_max=half) if half > 0.0 else None,
      history_length=history_length,
    )
  terms["command"] = ObservationTermCfg(
    func=envs_mdp.generated_commands, params={"command_name": COMMAND_NAME}
  )
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=True
  )


def go2_ppo_env_cfg(
  task: Go2VelocityTaskCfg | None = None, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """The same env for the PPO baseline: a noisy proprio-history actor and the
  privileged critic (with the height scan on stairs). Everything else, the
  reward included, is the SuperMimic env's."""
  cfg = go2_velocity_env_cfg(task, play=play)
  cfg.observations = {
    "actor": _ppo_actor_group(),
    "critic": cfg.observations["critic"],
  }
  return cfg
