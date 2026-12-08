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


def build_model(joint_names: list[str]) -> mujoco.MjModel:
  """go2.xml with the edits mjlab applies in training, plus a floor and lighting."""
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
    name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.3, 0.5, 0.7], rgb2=[0.0, 0.0, 0.0], width=512, height=3072,
  )
  spec.add_texture(
    name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
    rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
    width=300, height=300,
  )
  floor_mat = spec.add_material(name="floor", texrepeat=[5, 5], reflectance=0.2)
  floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor"
  )
  spec.worldbody.add_light(
    name="sun", pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8],
    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
  )
  spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
  spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
  return spec.compile()


class Go2Policy:
  """Sensor reading, observation history and action mapping of the training env."""

  def __init__(self, model: mujoco.MjModel, session: ort.InferenceSession,
               meta: dict[str, str], noise: bool, rng: np.random.Generator):
    self.model, self.session, self.rng = model, session, rng
    self.joint_names = meta["joint_names"].split(",")
    self.default_q = floats(meta, "default_joint_pos")
    self.history_length = int(floats(meta, "observation_history_lengths")[0])
    self.input_name = session.get_inputs()[0].name

    # Action scale 0.25 * effort / stiffness (the metadata rounds it to 3 decimals).
    kinds = [joint_kind(n) for n in self.joint_names]
    self.action_scale = np.array([0.25 * ACTUATORS[k][2] / ACTUATORS[k][0] for k in kinds])
    if not np.allclose(self.action_scale, floats(meta, "action_scale"), atol=1e-3):
      sys.exit("Action scale differs from the policy metadata; check ACTUATORS.")
    kp = np.array([ACTUATORS[k][0] for k in kinds])
    kd = np.array([ACTUATORS[k][1] for k in kinds])
    if not (np.allclose(kp, floats(meta, "joint_stiffness"))
            and np.allclose(kd, floats(meta, "joint_damping"))):
      sys.exit("PD gains differ from the policy metadata; check ACTUATORS.")

    self.qpos_adr = np.array([model.joint(n).qposadr[0] for n in self.joint_names])
    self.qvel_adr = np.array([model.joint(n).dofadr[0] for n in self.joint_names])
    self.ctrl_ids = np.array([model.actuator(n).id for n in self.joint_names])
    gyro = model.sensor("imu_ang_vel")
    self.gyro_slice = slice(gyro.adr[0], gyro.adr[0] + 3)

    n = len(self.joint_names)
    self.widths = [3, 3, n, n, n]
    self.frame_dim = sum(self.widths)
    expected = self.history_length * self.frame_dim + 3
    if session.get_inputs()[0].shape[-1] != expected:
      sys.exit(f"Policy input is {session.get_inputs()[0].shape}, expected {expected}.")
    self.noise = (
      np.concatenate([np.full(w, NOISE[t]) for t, w in zip(TERMS, self.widths)])
      if noise else None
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
    data.qpos[0:3] = [0.0, 0.0, BASE_START_HEIGHT]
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
    frame = np.concatenate([
      self.projected_gravity(data),
      data.sensordata[self.gyro_slice],
      data.qpos[self.qpos_adr] + self.encoder_bias - self.default_q,
      data.qvel[self.qvel_adr],
      self.last_action,
    ])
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
      parts.append(self.history[:, start:start + w].reshape(-1))
      start += w
    obs = np.concatenate(parts + [command]).astype(np.float32)[None]
    action = self.session.run(None, {self.input_name: obs})[0][0].astype(np.float64)
    self.last_action = action
    target = self.default_q + self.action_scale * action - self.encoder_bias
    data.ctrl[self.ctrl_ids] = target

  def fallen(self, data: mujoco.MjData) -> bool:
    return data.qpos[2] < MIN_ROOT_HEIGHT or 1.0 + self.projected_gravity(data)[2] > MAX_TILT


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
      KEY_UP: (0, STEP), KEY_DOWN: (0, -STEP), KP[8]: (0, STEP), KP[2]: (0, -STEP),
      KEY_PAGE_UP: (1, STEP), KEY_PAGE_DOWN: (1, -STEP), KP[4]: (1, STEP), KP[6]: (1, -STEP),
      KEY_LEFT: (2, STEP), KEY_RIGHT: (2, -STEP), KP[7]: (2, STEP), KP[9]: (2, -STEP),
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
      elif line:
        try:
          values = [float(v) for v in line.replace(",", " ").split()]
          self.set(np.array((values + [0.0, 0.0, 0.0])[:3]))
        except ValueError:
          print(f"\n[cmd] expected 'vx vy wz', 'r' or '0', got {line!r}")
    if self.random_mode and sim_time >= self.next_resample:
      self.next_resample = sim_time + RESAMPLE_S
      if self.rng.random() < STANDING_PROB:
        self.set(np.zeros(3))
      else:
        self.set(self.rng.uniform(CMD_RANGES[:, 0], CMD_RANGES[:, 1]))


SYSTEM_LIBSTDCXX = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")


def reexec_with_system_libstdcxx() -> None:
  """Restart under the system libstdc++ when running from conda.

  Conda's Python ships an older libstdc++ that shadows the system one; the system
  OpenGL driver then fails to load and the viewer dies with "GLX: No GLXFBConfigs
  returned / could not create window". Preloading the system library fixes it.
  """
  conda_libstdcxx = Path(sys.prefix) / "lib" / "libstdc++.so.6"
  if (sys.platform != "linux" or "LD_PRELOAD" in os.environ
      or not SYSTEM_LIBSTDCXX.exists() or not conda_libstdcxx.exists()):
    return
  env = dict(os.environ, LD_PRELOAD=str(SYSTEM_LIBSTDCXX))
  os.execve(sys.executable, [sys.executable, *sys.argv], env)


def run(args: argparse.Namespace) -> None:
  policy_path = Path(args.policy) if args.policy else newest_policy()
  session, meta = load_policy(policy_path)
  joint_names = meta["joint_names"].split(",")
  model = build_model(joint_names)
  data = mujoco.MjData(model)
  rng = np.random.default_rng(args.seed)
  policy = Go2Policy(model, session, meta, noise=args.noise, rng=rng)
  commander = Commander(np.array(args.cmd, dtype=float), args.random, rng)
  policy.reset(data)
  print(f"[INFO] Policy {policy_path.relative_to(REPO_ROOT) if policy_path.is_relative_to(REPO_ROOT) else policy_path}")
  print(f"[INFO] MuJoCo {mujoco.__version__}, control {1 / CONTROL_DT:.0f} Hz, "
        f"history {policy.history_length} frames, sensor noise {'on' if args.noise else 'off'}")

  falls, steps, errors = 0, 0, []
  vel_window: list[np.ndarray] = []
  last_print = 0.0

  def control_step() -> None:
    nonlocal falls, steps
    commander.poll(data.time)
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
    del vel_window[:-int(1.0 / CONTROL_DT)]
    if data.time % RESAMPLE_S > 1.0:  # skip the first second after a command change
      errors.append(np.abs(velocity - commander.command))
    if policy.fallen(data):
      falls += 1
      print(f"\n[fall] at t={data.time:.1f}s with command {commander.command.tolist()}; resetting")
      policy.reset(data)

  def status_values() -> tuple[np.ndarray, np.ndarray]:
    mean_v = np.mean(vel_window, axis=0) if vel_window else np.zeros(3)
    return commander.command, mean_v

  def status() -> str:
    c, v = status_values()
    return (f"t={data.time:6.1f}s  cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}"
            f"  |  actual (1 s avg) vx {v[0]:+.2f} vy {v[1]:+.2f} wz {v[2]:+.2f}"
            f"  |  falls {falls}")

  def overlay() -> tuple:
    c, v = status_values()
    labels = "time\ncommand  vx vy wz\nactual   vx vy wz\nfalls"
    values = (f"{data.time:.1f} s\n{c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}\n"
              f"{v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}\n{falls}")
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
    print("[INFO] Keys: Up/Down forward, Left/Right turn, PgUp/PgDn sideways, "
          "numpad 5 stop, Backspace reset. Terminal: 'vx vy wz', '0', 'r'.")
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
  print(f"[DONE] {steps * CONTROL_DT:.1f}s simulated, {falls} falls, mean tracking error "
        f"(after the first second of each command): vx {err[0]:.3f} m/s, vy {err[1]:.3f} m/s, "
        f"wz {err[2]:.3f} rad/s")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--policy", help="policy_velocity.onnx (default: newest under logs/go2_velocity)")
  parser.add_argument("--cmd", nargs=3, type=float, default=[0.0, 0.0, 0.0],
                      metavar=("VX", "VY", "WZ"), help="initial command (m/s, m/s, rad/s)")
  parser.add_argument("--random", action="store_true",
                      help="resample a random command every 5 s, as in training")
  parser.add_argument("--noise", action="store_true", help="add the training sensor noise")
  parser.add_argument("--headless", action="store_true", help="no viewer; print a summary")
  parser.add_argument("--seconds", type=float, default=0.0,
                      help="stop after this much sim time (headless default 60)")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  if args.headless and args.seconds <= 0:
    args.seconds = 60.0
  if not args.headless:
    reexec_with_system_libstdcxx()
  run(args)


if __name__ == "__main__":
  main()
