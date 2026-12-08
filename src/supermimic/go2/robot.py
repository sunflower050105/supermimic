"""Unitree Go2 entity for mjlab.

The MJCF and meshes in ``xmls/`` are copied from unitree_rl_mjlab (Apache-2.0),
which derives them from MuJoCo Menagerie. Gains, effort limits, armature and
collisions follow unitree_rl_mjlab's Go2. The action scale follows SuperMimic /
BeyondMimic: ``q_sp = alpha * a + q0`` with ``alpha = 0.25 * effort_limit /
stiffness`` per joint (Appendix A), as mjlab's Go1 and G1 configs do.

The default pose uses mjlab's 0.9 / -1.8 thigh / calf angles with the hips
rolled 0.1 rad outward (Unitree's own sign: right hips negative). mjlab's Go1
rolls them inward; outward gives the wider, steadier stance.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GO2_XML: Path = Path(__file__).parent / "xmls" / "go2.xml"

BASE_BODY_NAME = "base_link"
FOOT_NAMES = ("FR", "FL", "RR", "RL")
FOOT_GEOM_NAMES = tuple(f"{name}_foot_collision" for name in FOOT_NAMES)
FOOT_SITE_NAMES = FOOT_NAMES
FOOT_RADIUS = 0.022


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(GO2_XML))


##
# Actuators (unitree_rl_mjlab Go2).
##

GO2_HIP_THIGH_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
  stiffness=20.0,
  damping=1.0,
  effort_limit=23.5,
  armature=0.01,
)
GO2_CALF_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_calf_joint",),
  stiffness=40.0,
  damping=2.0,
  effort_limit=45.0,
  armature=0.02,
)

##
# Initial state.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.30),
  joint_pos={
    ".*thigh_joint": 0.9,
    ".*calf_joint": -1.8,
    ".*R_hip_joint": -0.1,
    ".*L_hip_joint": 0.1,
  },
  joint_vel={".*": 0.0},
)

##
# Collisions (unitree_rl_mjlab Go2): every collision geom touches the terrain,
# no self-collisions, feet get condim 3 and their own friction and solimp.
##

_FOOT_REGEX = "^[FR][LR]_foot_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={_FOOT_REGEX: 3, ".*_collision": 1},
  priority={_FOOT_REGEX: 1, ".*": 0},
  friction={_FOOT_REGEX: (0.6,)},
  solimp={_FOOT_REGEX: (0.9, 0.95, 0.023)},
  contype=1,
  conaffinity=0,
)

GO2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(GO2_HIP_THIGH_ACTUATOR, GO2_CALF_ACTUATOR),
  soft_joint_pos_limit_factor=0.9,
)

GO2_ACTION_SCALE: dict[str, float] = {}
for _actuator in GO2_ARTICULATION.actuators:
  assert isinstance(_actuator, BuiltinPositionActuatorCfg)
  assert _actuator.effort_limit is not None
  for _name in _actuator.target_names_expr:
    GO2_ACTION_SCALE[_name] = 0.25 * _actuator.effort_limit / _actuator.stiffness


def get_go2_robot_cfg() -> EntityCfg:
  """A fresh Go2 entity config (a new instance each call, safe to mutate)."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=GO2_ARTICULATION,
  )
