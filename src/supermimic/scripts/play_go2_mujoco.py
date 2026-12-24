"""Watch the trained Go2 velocity policy in plain MuJoCo (sim-to-sim).

Runs the exported ``policy_velocity.onnx`` on the CPU MuJoCo simulator, the way a
deployment loop would: it reads the sensors, builds the 10-frame observation
history, runs the policy at 50 Hz and sends joint position targets. It needs only
numpy, mujoco and onnxruntime (no torch, no mjlab), so it runs on a laptop.

  python3 src/supermimic/scripts/play_go2_mujoco.py                  # newest run, keyboard
  python3 src/supermimic/scripts/play_go2_mujoco.py --cmd 1.0 0 0    # walk forward at 1 m/s
  python3 src/supermimic/scripts/play_go2_mujoco.py --random         # training-style commands
  python3 src/supermimic/scripts/play_go2_mujoco.py --headless --random --seconds 60

Viewer keys (the command is in the robot's frame):
  Up / Down          forward speed  +/- 0.1 m/s
  Left / Right       turn rate      +/- 0.1 rad/s (Left turns left)
  Page Up / Down     sideways speed +/- 0.1 m/s (Page Up goes left)
  numpad 8/2, 4/6, 7/9 the same three axes; numpad 5 stops
  Backspace          reset the robot
In the terminal, type "vx vy wz" + Enter to set a command, "0" to stop, "r" to reset.

Stairs: give a ``terrain.npz`` written by ``export_go2_stairs.py`` (the training
terrain, box for box) and the tile to start on: a terrain (flat, up = a pit to climb
out of, down = a pyramid to walk down) and a row (0-9: step height 0.04 to 0.20 m).
A policy next to a ``terrain.npz`` uses it by default. The PPO baseline's ONNX works
as is; the height-scan run's ONNX also gets the scan, computed from the terrain's
height map exactly as in training (shown as orange dots; ``--hide-scan`` hides them).

  python3 src/supermimic/scripts/play_go2_mujoco.py \\
      --policy logs/go2_stairs/<time>/policy_velocity.onnx --tile up 5 --cmd 0.6 0 0
  python3 src/supermimic/scripts/play_go2_mujoco.py \\
      --policy logs/rsl_rl/go2_stairs_ppo/<time>/<time>_go2-stairs-ppo.onnx \\
      --terrain logs/go2_stairs/<time>/terrain.npz --tile down 9 --cmd 0.6 0 0
In the terminal, "t up 5" moves the robot to another tile (also "t down 3", "t flat").
On stairs the fall rule takes the base height above the lowest foot, as training does.

JEPLO's stair benchmark: ``--terrain jeplo`` builds JEPLO's ten-step course (0.20 m
rises, 0.30 m runs, 1.6 m wide, landing at 2 m; its first riser 3 m ahead) with
JEPLO's foot friction 0.4. ``eval_go2_jeplo_stairs.py`` scores it as JEPLO does.

  python3 src/supermimic/scripts/play_go2_mujoco.py \\
      --policy logs/go2_stairs/<time>/policy_velocity.onnx --terrain jeplo --cmd 0.8 0 0

The model matches training (``go2/robot.py`` and the run's mjlab config): the same
go2.xml, <position> actuators with the trained PD gains, torque limits and
armature, the collision rule of ``FULL_COLLISION``, a 5 ms implicitfast/Newton step
with 10 solver and 20 line-search iterations, and the policy every 4 steps. The
simulator differs (MuJoCo C on the CPU here, MuJoCo Warp on the GPU in training),
so this doubles as a sim-to-sim check.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[3]
GO2_XML = REPO_ROOT / "src" / "supermimic" / "go2" / "xmls" / "go2.xml"

# Simulation, as the run's env_cfg.sim and decimation.
TIMESTEP = 0.005
DECIMATION = 4
CONTROL_DT = TIMESTEP * DECIMATION

# Actuators, as go2/robot.py: (stiffness, damping, effort limit, armature).
# Stiffness and damping are also checked against the ONNX metadata.
ACTUATORS = {
  "hip": (20.0, 1.0, 23.5, 0.01),
  "thigh": (20.0, 1.0, 23.5, 0.01),
  "calf": (40.0, 2.0, 45.0, 0.02),
}

# Start pose, as go2/robot.py INIT_STATE plus the mean reset height offset.
BASE_START_HEIGHT = 0.33

# Fall rule, as Go2TerminationCfg.
MIN_ROOT_HEIGHT = 0.15
MAX_TILT = 0.7

# Command ranges, as Go2CommandCfg; commands outside them are clamped.
CMD_RANGES = np.array([[-1.0, 1.5], [-0.8, 0.8], [-1.5, 1.5]])
STANDING_PROB = 0.1
RESAMPLE_S = 5.0

# Observation layout of the actor group and its training noise (uniform half-widths,
# representations.PROPRIO_NOISE_HALF_WIDTHS).
TERMS = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions")
NOISE = {
  "projected_gravity": 0.05,
  "base_ang_vel": 0.2,
  "joint_pos": 0.01,
  "joint_vel": 0.5,
  "actions": 0.0,
}

FOOT_REGEX_NAMES = {f"{leg}_foot_collision" for leg in ("FR", "FL", "RR", "RL")}
# Foot sites and sole radius, as go2/robot.py FOOT_SITE_NAMES and FOOT_RADIUS.
FOOT_SITES = ("FR", "FL", "RR", "RL")
FOOT_RADIUS = 0.022
TILE_ALIASES = {
  "up": "stairs_up",
  "down": "stairs_down",
  "flat": "flat",
  "benchmark": "benchmark_stairs",
}
DEFAULT_TILE = ("up", "4")

# GLFW key codes.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN = 266, 267
KP = {i: 320 + i for i in range(10)}
STEP = 0.1


def newest_policy() -> Path:
  runs = sorted((REPO_ROOT / "logs" / "go2_velocity").glob("*/policy_velocity.onnx"))
  if not runs:
    sys.exit("No logs/go2_velocity/*/policy_velocity.onnx found; pass --policy.")
  return runs[-1]


def load_policy(path: Path) -> tuple[ort.InferenceSession, dict[str, str]]:
  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  meta = session.get_modelmeta().custom_metadata_map
  return session, meta


def floats(meta: dict[str, str], key: str) -> np.ndarray:
  return np.array([float(x) for x in meta[key].split(",")])


def joint_kind(joint_name: str) -> str:
  return joint_name.split("_")[1]  # FL_hip_joint -> hip


class Terrain:
  """The training terrain, as ``export_go2_stairs.py`` writes it (``terrain.npz``):
  the terrain boxes, the height map the scan reads, and the tiles. The same arrays
  can come from memory (``eval_go2_jeplo_stairs.benchmark_terrain``), with a label."""

  def __init__(self, source: Path | dict[str, np.ndarray], label: str = ""):
    if isinstance(source, dict):
      z, self.label = source, label
    else:
      z, self.label = np.load(source), str(short_path(Path(source)))
    keys = list(z.keys())
    self.boxes = {k[len("box_") :]: z[k] for k in keys if k.startswith("box_")}
    self.heights = z["heights"].astype(np.float64)
    self.lower = z["heights_lower"].astype(np.float64)
    self.resolution = float(z["heights_resolution"])
    self.origins = z["tile_origin"]
    self.names = [str(n) for n in z["tile_terrain"]]
    self.step_height = z["tile_step_height"]
    self.tread = z["tile_tread"]
    # Training's terrain is boxes only; JEPLO's benchmark puts boxes on a plane.
    self.floor_plane = bool(z["floor_plane"]) if "floor_plane" in keys else False

  def add_to(self, spec: mujoco.MjSpec) -> None:
    b = self.boxes
    for k in range(len(b["pos"])):
      geom = spec.worldbody.add_geom(
        name=f"terrain_{k}", type=mujoco.mjtGeom.mjGEOM_BOX
      )
      geom.pos, geom.quat, geom.size = b["pos"][k], b["quat"][k], b["size"][k]
      geom.rgba, geom.friction = b["rgba"][k], b["friction"][k]
      geom.condim, geom.priority = int(b["condim"][k]), int(b["priority"][k])
      geom.solmix, geom.margin, geom.gap = (
        float(b["solmix"][k]),
        float(b["margin"][k]),
        float(b["gap"][k]),
      )
      geom.solref, geom.solimp = b["solref"][k], b["solimp"][k]
      geom.contype, geom.conaffinity = int(b["contype"][k]), int(b["conaffinity"][k])

  def ground(self, xy: np.ndarray) -> np.ndarray:
    """Ground height under world points ``xy`` (..., 2): bilinear on the map,
    edge value outside it (``go2.terrain.TerrainHeightMap.height``)."""
    nx, ny = self.heights.shape
    g = (xy - self.lower) / self.resolution - 0.5
    g0 = np.floor(g)
    fx, fy = (g - g0)[..., 0], (g - g0)[..., 1]
    g0 = g0.astype(int)
    ix0, ix1 = np.clip(g0[..., 0], 0, nx - 1), np.clip(g0[..., 0] + 1, 0, nx - 1)
    iy0, iy1 = np.clip(g0[..., 1], 0, ny - 1), np.clip(g0[..., 1] + 1, 0, ny - 1)
    h = self.heights
    return (1 - fx) * ((1 - fy) * h[ix0, iy0] + fy * h[ix0, iy1]) + fx * (
      (1 - fy) * h[ix1, iy0] + fy * h[ix1, iy1]
    )

  def tile(self, name: str, row: int) -> tuple[np.ndarray, str]:
    """Spawn origin and a description of tile ``(name, row)``."""
    name = TILE_ALIASES.get(name, name)
    if name not in self.names:
      raise ValueError(f"terrain {name!r} not in {self.names} (or up/down/flat)")
    rows = len(self.origins)
    if not 0 <= row < rows:
      raise ValueError(f"row {row} outside 0..{rows - 1}")
    col = self.names.index(name)
    text = f"{name} row {row}"
    if self.step_height[row, col] > 0:
      text += (
        f": step {self.step_height[row, col]:.3f} m, "
        f"tread ~{self.tread[row, col]:.2f} m"
      )
    return np.array(self.origins[row, col], dtype=float), text


def scan_offsets(size: np.ndarray, resolution: float) -> np.ndarray:
  """Scan grid ``(P, 2)`` in the heading frame, x-major (go2.terrain.scan_offsets)."""
  nx, ny = (round(s / resolution) + 1 for s in size)
  x = np.linspace(-size[0] / 2, size[0] / 2, nx)
  y = np.linspace(-size[1] / 2, size[1] / 2, ny)
  return np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)


def height_scan(
  terrain: Terrain, pos: np.ndarray, quat: np.ndarray, offsets: np.ndarray, clip: float
) -> tuple[np.ndarray, np.ndarray]:
  """Base height above the ground at the scan points, and the points on the
  ground (go2.terrain.height_scan). The points turn with the heading only, so
  they stay level when the base pitches or rolls."""
  w, x, y, z = quat
  fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)  # base x-axis in world
  norm = np.sqrt(fx * fx + fy * fy + 1e-8)
  c, s = fx / norm, fy / norm
  ox, oy = offsets[:, 0], offsets[:, 1]
  xy = np.stack([pos[0] + c * ox - s * oy, pos[1] + s * ox + c * oy], -1)
  ground = terrain.ground(xy)
  return np.clip(pos[2] - ground, -clip, clip), np.column_stack([xy, ground])


def build_model(
  joint_names: list[str], terrain: Terrain | None = None
) -> mujoco.MjModel:
  """go2.xml with the edits mjlab applies in training, plus the ground (a floor,
  or the stairs terrain) and lighting."""
  spec = mujoco.MjSpec.from_file(str(GO2_XML))

  opt = spec.option
  opt.timestep = TIMESTEP
  opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
  opt.iterations = 10
  opt.ls_iterations = 20
  opt.ls_tolerance = 0.01
  opt.tolerance = 1e-8
  opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  opt.impratio = 1.0
  opt.ccd_iterations = 50
  opt.gravity = [0.0, 0.0, -9.81]

  # Collisions, as FULL_COLLISION: every *_collision geom collides with the world
  # only; feet get condim 3, priority 1, friction 0.6 and a softer solimp; the
  # other geoms condim 1, priority 0. Geoms not matched (visuals) collide with nothing.
  for geom in spec.geoms:
    if geom.name.endswith("_collision"):
      geom.contype, geom.conaffinity = 1, 0
      if geom.name in FOOT_REGEX_NAMES:
        geom.condim, geom.priority = 3, 1
        geom.friction[0] = 0.6
        geom.solimp[:3] = [0.9, 0.95, 0.023]
      else:
        geom.condim, geom.priority = 1, 0
    else:
      geom.contype, geom.conaffinity = 0, 0

  # <position> actuators in joint order, as mjlab.utils.spec.create_position_actuator.
  for name in joint_names:
    kp, kd, effort, armature = ACTUATORS[joint_kind(name)]
    act = spec.add_actuator(name=name, target=name)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = kp
    act.biasprm[1] = -kp
    act.biasprm[2] = -kd
    act.inheritrange = 0.0
    act.ctrllimited = False
    act.forcelimited = True
    act.forcerange[:] = [-effort, effort]
    spec.joint(name).armature = armature

  # Floor (default plane: condim 3, friction 1, collides with the robot) and looks.
  spec.add_texture(
    name="skybox",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.3, 0.5, 0.7],
    rgb2=[0.0, 0.0, 0.0],
    width=512,
    height=3072,
  )
  spec.add_texture(
    name="grid",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    mark=mujoco.mjtMark.mjMARK_EDGE,
    rgb1=[0.2, 0.3, 0.4],
    rgb2=[0.1, 0.2, 0.3],
    markrgb=[0.8, 0.8, 0.8],
    width=300,
    height=300,
  )
  floor_mat = spec.add_material(name="floor", texrepeat=[5, 5], reflectance=0.2)
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  if terrain is None or terrain.floor_plane:
    spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      material="floor",
    )
  if terrain is not None:  # training's boxes cover the grid and a 20 m border
    terrain.add_to(spec)
  spec.worldbody.add_light(
    name="sun",
    pos=[0, 0, 3],
    dir=[0, 0, -1],
    diffuse=[0.8, 0.8, 0.8],
    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    castshadow=True,
  )
  spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
  spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
  return spec.compile()


class Go2Policy:
  """Sensor reading, observation history and action mapping of the training env."""

  def __init__(
    self,
    model: mujoco.MjModel,
    session: ort.InferenceSession,
    meta: dict[str, str],
    noise: bool,
    rng: np.random.Generator,
    terrain: Terrain | None = None,
  ):
    self.model, self.session, self.rng, self.terrain = model, session, rng, terrain
    self.joint_names = meta["joint_names"].split(",")
    self.default_q = floats(meta, "default_joint_pos")
    names = meta["observation_names"].split(",")
    if names[: len(TERMS) + 1] != [*TERMS, "command"]:
      sys.exit(
        f"Unexpected observation layout {names}; expected {[*TERMS, 'command']}."
      )
    # SuperMimic's export writes observation_history_lengths, mjlab's PPO export
    # observation_terms_history_length.
    lengths = meta.get(
      "observation_history_lengths", meta.get("observation_terms_history_length", "")
    )
    self.history_length = int(float(lengths.split(",")[0]))
    self.input_name = session.get_inputs()[0].name
    self.origin = np.zeros(3)  # spawn point: the tile's origin on stairs

    # Height scan (the scan run): a grid in the heading frame, x-major, as
    # go2.terrain.scan_offsets; the value is base z minus the ground, clipped.
    self.scan_offsets = np.zeros((0, 2))
    self.scan_points = np.zeros((0, 3))
    if "scan_size" in meta:
      if terrain is None:
        sys.exit("This policy reads a height scan; give --terrain (a terrain.npz).")
      self.scan_offsets = scan_offsets(
        floats(meta, "scan_size"), float(meta["scan_resolution"])
      )
      self.scan_clip = float(meta["scan_clip"])
      if abs(float(meta["scan_heightmap_resolution"]) - terrain.resolution) > 1e-9:
        sys.exit("The terrain's height map resolution differs from the policy's.")
    self.num_scan = len(self.scan_offsets)
    self.foot_site_ids = np.array([model.site(n).id for n in FOOT_SITES])

    # Action scale 0.25 * effort / stiffness (the metadata rounds it to 3 decimals).
    kinds = [joint_kind(n) for n in self.joint_names]
    self.action_scale = np.array(
      [0.25 * ACTUATORS[k][2] / ACTUATORS[k][0] for k in kinds]
    )
    if not np.allclose(self.action_scale, floats(meta, "action_scale"), atol=1e-3):
      sys.exit("Action scale differs from the policy metadata; check ACTUATORS.")
    kp = np.array([ACTUATORS[k][0] for k in kinds])
    kd = np.array([ACTUATORS[k][1] for k in kinds])
    if not (
      np.allclose(kp, floats(meta, "joint_stiffness"))
      and np.allclose(kd, floats(meta, "joint_damping"))
    ):
      sys.exit("PD gains differ from the policy metadata; check ACTUATORS.")

    self.qpos_adr = np.array([model.joint(n).qposadr[0] for n in self.joint_names])
    self.qvel_adr = np.array([model.joint(n).dofadr[0] for n in self.joint_names])
    self.ctrl_ids = np.array([model.actuator(n).id for n in self.joint_names])
    gyro = model.sensor("imu_ang_vel")
    self.gyro_slice = slice(gyro.adr[0], gyro.adr[0] + 3)

    n = len(self.joint_names)
    self.widths = [3, 3, n, n, n]
    self.frame_dim = sum(self.widths)
    expected = self.history_length * self.frame_dim + 3 + self.num_scan
    if session.get_inputs()[0].shape[-1] != expected:
      sys.exit(f"Policy input is {session.get_inputs()[0].shape}, expected {expected}.")
    self.noise = (
      np.concatenate(
        [np.full(w, NOISE[t]) for t, w in zip(TERMS, self.widths, strict=True)]
      )
      if noise
      else None
    )
    self.last_action = np.zeros(n)
    # Joint calibration offset, as mjlab's encoder_bias: the sensor reads q + bias
    # and the target sent to the actuator is shifted by -bias. Zero unless randomized.
    self.encoder_bias = np.zeros(n)
    self.history = np.zeros((self.history_length, self.frame_dim))

  def reset(self, data: mujoco.MjData, yaw: float = 0.0) -> None:
    sim_time = data.time  # keep the clock running across resets
    mujoco.mj_resetData(self.model, data)
    data.time = sim_time
    data.qpos[0:3] = self.origin + [0.0, 0.0, BASE_START_HEIGHT]
    data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    data.qpos[self.qpos_adr] = self.default_q
    data.ctrl[self.ctrl_ids] = self.default_q
    mujoco.mj_forward(self.model, data)
    self.last_action[:] = 0.0
    self.history[:] = self.sensor_frame(data)  # training seeds the history this way

  def projected_gravity(self, data: mujoco.MjData) -> np.ndarray:
    quat_inv = np.empty(4)
    mujoco.mju_negQuat(quat_inv, data.qpos[3:7])
    g_b = np.empty(3)
    mujoco.mju_rotVecQuat(g_b, np.array([0.0, 0.0, -1.0]), quat_inv)
    return g_b

  def sensor_frame(self, data: mujoco.MjData) -> np.ndarray:
    frame = np.concatenate(
      [
        self.projected_gravity(data),
        data.sensordata[self.gyro_slice],
        data.qpos[self.qpos_adr] + self.encoder_bias - self.default_q,
        data.qvel[self.qvel_adr],
        self.last_action,
      ]
    )
    if self.noise is not None:
      frame = frame + self.rng.uniform(-1.0, 1.0, frame.shape) * self.noise
    return frame

  def act(self, data: mujoco.MjData, command: np.ndarray) -> None:
    """Push the current sensors into the history, run the policy, set targets."""
    self.history = np.roll(self.history, -1, axis=0)
    self.history[-1] = self.sensor_frame(data)
    # Term-major input: each term's frames oldest to newest, then the command.
    parts, start = [], 0
    for w in self.widths:
      parts.append(self.history[:, start : start + w].reshape(-1))
      start += w
    goal = [command, self.scan(data)] if self.num_scan else [command]
    obs = np.concatenate(parts + goal).astype(np.float32)[None]
    action = self.session.run(None, {self.input_name: obs})[0][0].astype(np.float64)
    self.last_action = action
    target = self.default_q + self.action_scale * action - self.encoder_bias
    data.ctrl[self.ctrl_ids] = target

  def scan(self, data: mujoco.MjData) -> np.ndarray:
    values, self.scan_points = height_scan(
      self.terrain, data.qpos[0:3], data.qpos[3:7], self.scan_offsets, self.scan_clip
    )
    return values

  def base_height(self, data: mujoco.MjData) -> float:
    """The fall rule's base height: above the lowest sole on stairs
    (go2.mdp.fall_above_feet), above z = 0 on the flat floor (as flat training)."""
    if self.terrain is None:
      return data.qpos[2]
    return data.qpos[2] - data.site_xpos[self.foot_site_ids, 2].min() + FOOT_RADIUS

  def fallen(self, data: mujoco.MjData) -> bool:
    return (
      self.base_height(data) < MIN_ROOT_HEIGHT
      or 1.0 + self.projected_gravity(data)[2] > MAX_TILT
    )


def measured_velocity(data: mujoco.MjData) -> np.ndarray:
  """(v_x, v_y) in the heading frame and the world yaw rate, as the reward reads them."""
  w, x, y, z = data.qpos[3:7]
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s = np.cos(yaw), np.sin(yaw)
  vx, vy = data.qvel[0], data.qvel[1]
  rot = np.empty(9)
  mujoco.mju_quat2Mat(rot, data.qpos[3:7])
  wz = (rot.reshape(3, 3) @ data.qvel[3:6])[2]
  return np.array([c * vx + s * vy, -s * vx + c * vy, wz])


class Commander:
  """Holds the velocity command; keys, terminal lines and random resampling change it."""

  def __init__(self, initial: np.ndarray, random_mode: bool, rng: np.random.Generator):
    self.command = np.clip(initial, CMD_RANGES[:, 0], CMD_RANGES[:, 1])
    self.random_mode, self.rng = random_mode, rng
    self.next_resample = 0.0
    self.reset_requested = False
    self.tile_request: list[str] | None = None
    self.changed = True
    self.lines: queue.Queue[str] = queue.Queue()

  def set(self, command: np.ndarray) -> None:
    clipped = np.clip(command, CMD_RANGES[:, 0], CMD_RANGES[:, 1])
    if not np.allclose(clipped, command):
      print(f"\n[cmd] clamped to the training ranges {CMD_RANGES.tolist()}")
    self.command = np.round(clipped, 3)
    self.changed = True

  def nudge(self, axis: int, delta: float) -> None:
    command = self.command.copy()
    command[axis] += delta
    self.set(command)

  def key(self, keycode: int) -> None:
    bindings = {
      KEY_UP: (0, STEP),
      KEY_DOWN: (0, -STEP),
      KP[8]: (0, STEP),
      KP[2]: (0, -STEP),
      KEY_PAGE_UP: (1, STEP),
      KEY_PAGE_DOWN: (1, -STEP),
      KP[4]: (1, STEP),
      KP[6]: (1, -STEP),
      KEY_LEFT: (2, STEP),
      KEY_RIGHT: (2, -STEP),
      KP[7]: (2, STEP),
      KP[9]: (2, -STEP),
    }
    if keycode in bindings:
      self.nudge(*bindings[keycode])
    elif keycode in (KP[5], KP[0]):
      self.set(np.zeros(3))

  def read_terminal(self) -> None:
    for line in sys.stdin:
      self.lines.put(line.strip())

  def poll(self, sim_time: float) -> None:
    while not self.lines.empty():
      line = self.lines.get()
      if line in ("r", "reset"):
        self.reset_requested = True
      elif line in ("0", "s", "stop"):
        self.set(np.zeros(3))
      elif line.split()[:1] in (["t"], ["tile"]):
        words = line.split()[1:]
        self.tile_request = (words + ["0"])[:2] if words else None
        if self.tile_request is None:
          print("\n[tile] expected 't <up|down|flat> [row]'")
      elif line:
        try:
          values = [float(v) for v in line.replace(",", " ").split()]
          self.set(np.array((values + [0.0, 0.0, 0.0])[:3]))
        except ValueError:
          print(f"\n[cmd] expected 'vx vy wz', 'r', '0' or 't up 5', got {line!r}")
    if self.random_mode and sim_time >= self.next_resample:
      self.next_resample = sim_time + RESAMPLE_S
      if self.rng.random() < STANDING_PROB:
        self.set(np.zeros(3))
      else:
        self.set(self.rng.uniform(CMD_RANGES[:, 0], CMD_RANGES[:, 1]))


SCAN_DOT_SIZE = np.array([0.012, 0.0, 0.0])
SCAN_DOT_RGBA = np.array([1.0, 0.55, 0.0, 1.0], dtype=np.float32)


def draw_points(scn: mujoco.MjvScene, points: np.ndarray) -> None:
  """Show the scan points (on the ground) as dots in the viewer."""
  scn.ngeom = 0
  for p in points[: scn.maxgeom]:
    mujoco.mjv_initGeom(
      scn.geoms[scn.ngeom],
      mujoco.mjtGeom.mjGEOM_SPHERE,
      SCAN_DOT_SIZE,
      p,
      np.eye(3).ravel(),
      SCAN_DOT_RGBA,
    )
    scn.ngeom += 1


def short_path(path: Path) -> Path:
  path = path.resolve()
  return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


SYSTEM_LIBSTDCXX = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")


def reexec_with_system_libstdcxx() -> None:
  """Restart under the system libstdc++ when running from conda.

  Conda's Python ships an older libstdc++ that shadows the system one; the system
  OpenGL driver then fails to load and the viewer dies with "GLX: No GLXFBConfigs
  returned / could not create window". Preloading the system library fixes it.
  """
  conda_libstdcxx = Path(sys.prefix) / "lib" / "libstdc++.so.6"
  if (
    sys.platform != "linux"
    or "LD_PRELOAD" in os.environ
    or not SYSTEM_LIBSTDCXX.exists()
    or not conda_libstdcxx.exists()
  ):
    return
  env = dict(os.environ, LD_PRELOAD=str(SYSTEM_LIBSTDCXX))
  os.execve(sys.executable, [sys.executable, *sys.argv], env)


def run(args: argparse.Namespace) -> None:
  policy_path = Path(args.policy) if args.policy else newest_policy()
  session, meta = load_policy(policy_path)
  terrain = None
  jeplo = args.terrain == "jeplo"
  if jeplo:
    from eval_go2_jeplo_stairs import apply_contact, benchmark_terrain

    terrain = benchmark_terrain()
  elif args.terrain != "none":
    terrain_path = (
      Path(args.terrain) if args.terrain else policy_path.parent / "terrain.npz"
    )
    if terrain_path.exists():
      terrain = Terrain(terrain_path)
    elif args.terrain:
      sys.exit(f"No terrain file {terrain_path}; write one with export_go2_stairs.py.")
  joint_names = meta["joint_names"].split(",")
  model = build_model(joint_names, terrain)
  if jeplo:
    apply_contact(model)  # JEPLO's foot friction 0.4
  data = mujoco.MjData(model)
  rng = np.random.default_rng(args.seed)
  policy = Go2Policy(model, session, meta, noise=args.noise, rng=rng, terrain=terrain)
  commander = Commander(np.array(args.cmd, dtype=float), args.random, rng)
  tile_text = "flat floor"

  def go_to_tile(name: str, row: str) -> bool:
    nonlocal tile_text
    try:
      policy.origin, tile_text = terrain.tile(name, int(row))
    except ValueError as e:
      print(f"\n[tile] {e}")
      return False
    return True

  if terrain is not None:
    tile = args.tile or (
      DEFAULT_TILE
      if TILE_ALIASES[DEFAULT_TILE[0]] in terrain.names
      else (terrain.names[0], "0")
    )
    if not go_to_tile(*tile):
      sys.exit(1)
  policy.reset(data)
  print(f"[INFO] Policy {short_path(policy_path)}")
  print(
    f"[INFO] MuJoCo {mujoco.__version__}, control {1 / CONTROL_DT:.0f} Hz, "
    f"history {policy.history_length} frames, sensor noise {'on' if args.noise else 'off'}"
  )
  if terrain is not None:
    print(f"[INFO] Terrain {terrain.label}; start on {tile_text}")
  if policy.num_scan:
    print(f"[INFO] Height scan: {policy.num_scan} points in the policy input")

  falls, steps, errors = 0, 0, []
  vel_window: list[np.ndarray] = []
  last_print = 0.0

  def control_step() -> None:
    nonlocal falls, steps
    commander.poll(data.time)
    if commander.tile_request is not None:
      request, commander.tile_request = commander.tile_request, None
      if terrain is None:
        print("\n[tile] no terrain loaded (give --terrain)")
      elif go_to_tile(*request):
        commander.reset_requested = True
        print(f"\n[tile] {tile_text}")
    if commander.reset_requested:
      commander.reset_requested = False
      policy.reset(data)
      print("\n[reset]")
    policy.act(data, commander.command)
    for _ in range(DECIMATION):
      mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)  # fresh sensors for the next observation, as mjlab
    steps += 1
    velocity = measured_velocity(data)
    vel_window.append(velocity)
    del vel_window[: -int(1.0 / CONTROL_DT)]
    if data.time % RESAMPLE_S > 1.0:  # skip the first second after a command change
      errors.append(np.abs(velocity - commander.command))
    if policy.fallen(data):
      falls += 1
      print(
        f"\n[fall] at t={data.time:.1f}s with command {commander.command.tolist()}; resetting"
      )
      policy.reset(data)

  def status_values() -> tuple[np.ndarray, np.ndarray]:
    mean_v = np.mean(vel_window, axis=0) if vel_window else np.zeros(3)
    return commander.command, mean_v

  def travelled() -> tuple[float, float]:
    """Distance along x from the spawn point, and the ground height under the
    base relative to the spawn point (up tiles climb, down tiles descend)."""
    dx = data.qpos[0] - policy.origin[0]
    dz = (
      terrain.ground(data.qpos[:2]) - policy.origin[2] if terrain is not None else 0.0
    )
    return dx, float(dz)

  def status() -> str:
    c, v = status_values()
    text = (
      f"t={data.time:6.1f}s  cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}"
      f"  |  actual (1 s avg) vx {v[0]:+.2f} vy {v[1]:+.2f} wz {v[2]:+.2f}"
      f"  |  falls {falls}"
    )
    if terrain is not None:
      dx, dz = travelled()
      text += f"  |  x {dx:+.2f} m, ground {dz:+.2f} m"
    return text

  def overlay() -> tuple:
    c, v = status_values()
    labels = "time\ncommand  vx vy wz\nactual   vx vy wz\nfalls"
    values = (
      f"{data.time:.1f} s\n{c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}\n"
      f"{v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}\n{falls}"
    )
    if terrain is not None:
      dx, dz = travelled()
      labels += "\ntile\nfrom start x, ground"
      values += f"\n{tile_text}\n{dx:+.2f} m, {dz:+.2f} m"
    return (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values)

  if args.headless:
    total_steps = int(args.seconds / CONTROL_DT)
    for _ in range(total_steps):
      control_step()
      if data.time - last_print >= 5.0:
        last_print = data.time
        print(status())
  else:
    from mujoco import viewer as mj_viewer

    threading.Thread(target=commander.read_terminal, daemon=True).start()
    print(
      "[INFO] Keys: Up/Down forward, Left/Right turn, PgUp/PgDn sideways, "
      "numpad 5 stop, Backspace reset. Terminal: 'vx vy wz', '0', 'r'"
      + (", 't up 5'." if terrain is not None else ".")
    )
    with mj_viewer.launch_passive(model, data, key_callback=commander.key) as viewer:
      viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
      viewer.cam.trackbodyid = model.body("base_link").id
      viewer.cam.distance = 2.0
      viewer.cam.elevation = -15.0
      viewer.cam.azimuth = 135.0
      last_time = data.time
      deadline = time.perf_counter()
      # Step outside viewer.lock(), as MuJoCo's passive-viewer examples do: sync()
      # locks internally, and set_texts() deadlocks when called under the lock.
      while viewer.is_running() and (args.seconds <= 0 or data.time < args.seconds):
        if data.time < last_time:  # Backspace in the viewer reset the data
          policy.reset(data)
          commander.next_resample = data.time
        control_step()
        last_time = data.time
        if policy.num_scan and not args.hide_scan:
          with viewer.lock():
            draw_points(viewer.user_scn, policy.scan_points)
        viewer.sync()
        if time.perf_counter() - last_print >= 0.25:
          last_print = time.perf_counter()
          if hasattr(viewer, "set_texts"):
            viewer.set_texts(overlay())
          print("\r" + status(), end="", flush=True)
        # Real-time pacing on fixed deadlines, so sleep overshoot does not pile up.
        deadline = max(deadline + CONTROL_DT, time.perf_counter() - 0.1)
        time.sleep(max(0.0, deadline - time.perf_counter()))
    print()

  err = np.mean(errors, axis=0) if errors else np.full(3, np.nan)
  print(
    f"[DONE] {steps * CONTROL_DT:.1f}s simulated, {falls} falls, mean tracking error "
    f"(after the first second of each command): vx {err[0]:.3f} m/s, vy {err[1]:.3f} m/s, "
    f"wz {err[2]:.3f} rad/s"
  )
  if terrain is not None:
    dx, dz = travelled()
    print(
      f"[DONE] {tile_text}: at the end x {dx:+.2f} m from the start, "
      f"ground {dz:+.2f} m (since the last reset)"
    )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument(
    "--policy", help="policy_velocity.onnx (default: newest under logs/go2_velocity)"
  )
  parser.add_argument(
    "--cmd",
    nargs=3,
    type=float,
    default=[0.0, 0.0, 0.0],
    metavar=("VX", "VY", "WZ"),
    help="initial command (m/s, m/s, rad/s)",
  )
  parser.add_argument(
    "--random",
    action="store_true",
    help="resample a random command every 5 s, as in training",
  )
  parser.add_argument(
    "--noise", action="store_true", help="add the training sensor noise"
  )
  parser.add_argument(
    "--headless", action="store_true", help="no viewer; print a summary"
  )
  parser.add_argument(
    "--seconds",
    type=float,
    default=0.0,
    help="stop after this much sim time (headless default 60)",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--terrain",
    help="terrain.npz from export_go2_stairs.py (default: the one next "
    "to the policy, if any; 'none' for the flat floor; 'jeplo' for JEPLO's "
    "ten-step stair benchmark course)",
  )
  parser.add_argument(
    "--tile",
    nargs=2,
    default=None,
    metavar=("TERRAIN", "ROW"),
    help="start tile on the terrain: up/down/flat and row 0-9 "
    f"(default: {' '.join(DEFAULT_TILE)}; the course start with --terrain jeplo)",
  )
  parser.add_argument(
    "--hide-scan", action="store_true", help="do not draw the height-scan points"
  )
  args = parser.parse_args()
  if args.headless and args.seconds <= 0:
    args.seconds = 60.0
  if not args.headless:
    reexec_with_system_libstdcxx()
  run(args)


if __name__ == "__main__":
  main()
