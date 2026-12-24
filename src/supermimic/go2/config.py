"""Task configuration for the Go2 velocity port.

Values come from the SuperMimic paper (arXiv 2610.28480) where it gives one:
Table A.1 (observation noise, set in ``representations.PROPRIO_NOISE_HALF_WIDTHS``),
Table A.3 (domain randomization), Table A.6 (velocity reward and termination) and
Appendix G (command sampling). Values the paper cannot give for a quadruped are
marked ``Go2 adaptation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Go2RewardCfg:
  """Velocity-tracking reward of Table A.6.

  Every term is multiplied by the control period (0.02 s): mjlab's reward
  manager does it in the simulator, ``Go2VelocityWorldModelEnv`` in imagination.
  """

  lin_vel_weight: float = 2.0
  lin_vel_std: float = 0.5
  """``exp(-||v_xy - v_cmd||^2 / std^2)``, planar root velocity in the heading frame."""
  yaw_rate_weight: float = 2.0
  yaw_rate_scale: float = 0.5
  """``exp(-(w_z - w_cmd)^2 / scale)``: Table A.6 divides by 0.5, not 0.5^2."""
  action_smoothness_weight: float = -0.3
  joint_limit_weight: float = -2.0
  sideways_lean_weight: float = -4.0
  """``sin^2`` of the sideways lean of the base z-axis; forward lean is free."""
  roll_pitch_rate_weight: float = -0.05

  def weights(self) -> dict[str, float]:
    """Term name -> weight, in the order the env cfg registers them."""
    return {
      "track_lin_vel": self.lin_vel_weight,
      "track_yaw_rate": self.yaw_rate_weight,
      "action_smoothness": self.action_smoothness_weight,
      "joint_limit": self.joint_limit_weight,
      "sideways_lean": self.sideways_lean_weight,
      "roll_pitch_rate": self.roll_pitch_rate_weight,
    }

  def max_step_reward(self) -> float:
    """Sum of positive weights: the per-step reward ceiling before the dt factor."""
    return sum(w for w in self.weights().values() if w > 0.0)


@dataclass
class Go2TerminationCfg:
  """Fall rule of Table A.6: ``h_root < min_root_height or 1 + u_z > max_tilt``."""

  min_root_height: float = 0.15
  """Go2 adaptation. The G1 uses 0.35 m; the Go2 base stands at about 0.28 m."""
  max_tilt: float = 0.7
  """``1 + u_z`` with ``u_z`` the z of the unit gravity direction in the base
  frame: 0 upright, 2 upside down; 0.7 is about 73 degrees (paper value)."""


@dataclass
class Go2CommandCfg:
  """Velocity commands ``(v_x, v_y, w_z)``, resampled as in Appendix G."""

  lin_vel_x: tuple[float, float] = (-1.0, 1.5)
  """Go2 adaptation (G1: -1.5 to 2.0 m/s)."""
  lin_vel_y: tuple[float, float] = (-0.8, 0.8)
  """Go2 adaptation (G1: +-1.32 m/s)."""
  ang_vel_z: tuple[float, float] = (-1.5, 1.5)
  """Go2 adaptation (G1: +-3.35 rad/s)."""
  standing_prob: float = 0.1
  """Share of commands zeroed to standing (paper value)."""
  resampling_time_s: float = 5.0
  """Every 250 control steps (paper value)."""


@dataclass
class Go2DomainRandCfg:
  """Table A.3. These per-env values are the world model's sim context."""

  foot_friction: tuple[float, float] = (0.3, 1.2)
  encoder_bias: tuple[float, float] = (-0.01, 0.01)
  """Joint calibration offsets [rad]."""
  base_com_x: tuple[float, float] = (-0.025, 0.025)
  base_com_y: tuple[float, float] = (-0.05, 0.05)
  base_com_z: tuple[float, float] = (-0.05, 0.05)
  """Centre-of-mass offset [m] of the torso; on the Go2 that is ``base_link``."""


@dataclass
class Go2VelocityTaskCfg:
  """Everything the env and the world model must agree on."""

  reward: Go2RewardCfg = field(default_factory=Go2RewardCfg)
  termination: Go2TerminationCfg = field(default_factory=Go2TerminationCfg)
  command: Go2CommandCfg = field(default_factory=Go2CommandCfg)
  domain_rand: Go2DomainRandCfg = field(default_factory=Go2DomainRandCfg)
  episode_length_s: float = 20.0


@dataclass
class Go2StairsCfg:
  """Up and down pyramid stairs, sized to JEPLO's stair terrain.

  JEPLO (``go2_parkour``) trains on 9 m pyramid stairs with step heights from
  0.04 to 0.2 m over its difficulty range, treads of 0.25 to 0.35 m and a 2 m
  platform. Here each difficulty row raises the step height linearly, so row
  ``r`` of ``num_rows`` has ``0.04 + 0.16 r / (num_rows - 1)`` m steps.
  """

  num_rows: int = 10
  """Difficulty levels of the terrain curriculum."""
  tile_size: float = 9.0
  border_width: float = 20.0
  step_height: tuple[float, float] = (0.04, 0.20)
  tread: tuple[float, float] = (0.25, 0.35)
  """Tread depth [m], drawn once per tile (JEPLO draws it per tile too)."""
  platform_width: float = 2.0
  flat_proportion: float = 0.2
  up_proportion: float = 0.4
  """Inverted pyramid: the robot spawns in the pit and climbs out."""
  down_proportion: float = 0.4
  """Pyramid: the robot spawns on the top platform and walks down."""
  max_init_level: int = 2
  """Robots start uniformly on rows 0..max_init_level."""
  seed: int = 0
  """Fixed so every run, and the evaluation, sees the same staircases."""
  height_scan: bool = False
  """Privileged upper bound: give the world model, actor and critic a height scan
  read from the known terrain at the (imagined) base pose. False is the blind run."""
  scan_size: tuple[float, float] = (1.6, 1.0)
  """Length and width [m] of the scan grid, centred on the base, yaw-aligned."""
  scan_resolution: float = 0.1
  heightmap_resolution: float = 0.02
  """Cell size [m] of the rasterized terrain the scan and the critic read."""


@dataclass
class Go2StairsTaskCfg(Go2VelocityTaskCfg):
  """The velocity task on stairs; the reward, commands and randomization are the
  flat task's, so the two runs differ only in the ground."""

  stairs: Go2StairsCfg = field(default_factory=Go2StairsCfg)
