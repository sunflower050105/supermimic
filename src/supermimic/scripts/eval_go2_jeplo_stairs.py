"""JEPLO's ten-step stair benchmark, in plain MuJoCo on the CPU, for the Go2 policies.

The course, trial and scoring rule are JEPLO's MuJoCo stair benchmark
(``JEPLO-main/deployment/evaluation/velocity_benchmark``, terrain
``benchmark_stairs``, scoring rule ``stair_landing_v1``):

- Course (``scene_benchmark_stairs.xml``): ten 0.20 m rises with 0.30 m runs,
  1.60 m wide, then a 1.20 m landing at 2.00 m. The first riser is 3.0 m ahead of
  the robot's start. The scene's two loose obstacles beside the start (``obst1``,
  ``obst2``) are kept and the floor is a plane. The scene's other terrain groups
  are moved away during the benchmark; they are left out here.
- Trial: the robot starts at the origin facing +x and stands for 2 s at zero
  command. It must then be upright and within 0.15 m and 5 degrees of its start,
  or the trial is invalid. Then it gets ``(v, 0, wz)`` until it succeeds, fails
  or the deadline passes. ``wz`` comes from the IMU yaw hold of JEPLO's
  controller: ``clamp(2 * yaw error - 0.25 * gyro_z, -1, 1)``, with the
  heading latched at the first forward command.
- Success: all four feet are on the landing (inside its footprint, no lower
  than 3 cm below its top). Each foot has touched its top in the last 0.5 s.
  The base is over the landing, at least 0.16 m above it and tilted at most
  30 degrees. All of this holds for 0.2 s before the deadline.
- A fall is the base below z = 0.16 m or tilted over 60 degrees for 0.2 s.
  Leaving the course is ``|y| > 0.8 m``. Both take precedence over success.
- Friction: JEPLO's feet have friction 0.4 and contact priority 1, so every foot
  contact has friction 0.4. That is the baseline here too (training randomized
  foot friction over 0.3-1.2). ``--stair-friction 1.0`` raises the steps and
  landing alone to 1.0, as JEPLO's ``--stair-contact-friction 1.0`` does.

What still differs from JEPLO's runs:
- The robot is training's Go2 model (feet: condim 3, no torsional or rolling
  friction; JEPLO's: condim 6).
- Perception: JEPLO's policy sees LiDAR depth. These policies are blind or read
  training's privileged height scan.
- The loop is lockstep at 50 Hz, not asynchronous processes.
- Trials differ only in training's sensor noise, seeded per trial; the seeds
  are paired across speeds. JEPLO adds no pose randomization either.

``--stair-centering`` is JEPLO's own diagnostic, not its benchmark: from the
simulator's lateral position it commands ``vy = clamp(-0.8 y, -0.3, 0.3)``
toward the centre line. It separates climbing from drifting off the course.

``--warmup-yaw-hold`` is not JEPLO's protocol: the yaw hold also runs during the
warmup, steering back to the course heading. mjlab's PPO policy steps in place
and turns about 3 degrees/s at zero command, so after 2 s most of its trials
fail JEPLO's 5-degree start check (invalid). A looser check would not help:
the yaw hold latches the heading at the start command, so a 9-degree offset
walks off the 1.6 m course.

It needs only numpy, mujoco and onnxruntime, plus ``matplotlib`` for the plot.

  python3 src/supermimic/scripts/eval_go2_jeplo_stairs.py \\
      --policy PPO=logs/rsl_rl/go2_stairs_ppo/<time>/<time>_go2-stairs-ppo.onnx \\
               blind=logs/go2_stairs/<blind run>/policy_velocity.onnx \\
               scan=logs/go2_stairs/<scan run>/policy_velocity.onnx

The defaults are the JEPLO runner's: 0.8 and 1.0 m/s, 100 trials per speed, a
16 s deadline and friction 0.4. JEPLO's saved MuJoCo runs mostly used
``--stair-friction 1.0 --duration 30``. Writes ``trials.csv``, ``summary.csv``,
``summary.json`` and ``jeplo_stairs.png`` to ``--out`` (default
``logs/go2_stairs/jeplo_benchmark/<condition>/``). To watch the course:
``play_go2_mujoco.py --terrain jeplo``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_go2_mujoco import (  # noqa: E402
  CONTROL_DT,
  DECIMATION,
  FOOT_REGEX_NAMES,
  REPO_ROOT,
  Go2Policy,
  Terrain,
  build_model,
)

SCORING_RULE = "stair_landing_v1"

# Course, as scene_benchmark_stairs.xml: the ``benchmark_stairs`` body sits 3.0 m
# ahead of the robot (terrain_switcher.h, front_distance_), facing its heading.
COURSE_START = 3.0
NUM_STEPS, RISE, RUN = 10, 0.20, 0.30
HALF_WIDTH = 0.8
LANDING_LENGTH = 1.2
OBSTACLES = (  # (centre, half size), loose in the scene's worldbody
  ((-1.0, 1.2, 0.15), (0.25, 0.25, 1.0)),
  ((-0.25, 1.2, 0.15), (0.1, 0.1, 1.2)),
)
STEP_RGBA = ((0.55, 0.55, 0.55, 1.0), (0.50, 0.50, 0.50, 1.0))
LANDING_RGBA = (0.45, 0.45, 0.45, 1.0)
OBSTACLE_RGBA = (0.6, 1.0, 0.1, 1.0)
STAIR_FRICTION = (3.0, 0.005, 0.0001)  # as the scene; the feet's 0.4 wins (priority)
LANDING = NUM_STEPS  # box index of the landing; steps are 0..9
LANDING_GEOM = f"terrain_{LANDING}"
# Height map for the scan: the course plus floor margin, as training's resolution.
MAP_LOWER, MAP_UPPER, MAP_RESOLUTION = (-6.0, -4.0), (12.0, 4.0), 0.02

# Contacts (JEPLO go2.xml: foot class friction 0.4, priority 1).
FOOT_FRICTION = 0.4

# Trial (run.py, velocity_trial.h).
WARMUP_S = 2.0
START_MAX_XY, START_MAX_YAW_DEG, START_MAX_TILT_DEG, START_MIN_Z = 0.15, 5.0, 20.0, 0.16
FALL_Z, FALL_TILT_DEG, FALL_HOLD_S = 0.16, 60.0, 0.2
CORRIDOR = 0.8
# Yaw hold (deploy.cpp defaults; imu_yaw_hold.h).
YAW_KP, YAW_KD, YAW_MAX_WZ = 2.0, 0.25, 1.0
# Stair centering, JEPLO's privileged diagnostic (run.py --center-kp, --center-max-vy).
CENTER_KP, CENTER_MAX_VY = 0.8, 0.3


def benchmark_terrain() -> Terrain:
  """JEPLO's stair course in the ``terrain.npz`` layout, on a plane floor."""
  pos, size, rgba = [], [], []
  for k in range(NUM_STEPS):
    top = RISE * (k + 1)
    pos.append((COURSE_START + RUN * (k + 0.5), 0.0, top / 2))
    size.append((RUN / 2, HALF_WIDTH, top / 2))
    rgba.append(STEP_RGBA[k % 2])
  top = RISE * NUM_STEPS
  pos.append((COURSE_START + RUN * NUM_STEPS + LANDING_LENGTH / 2, 0.0, top / 2))
  size.append((LANDING_LENGTH / 2, HALF_WIDTH, top / 2))
  rgba.append(LANDING_RGBA)
  for centre, half in OBSTACLES:
    pos.append(centre)
    size.append(half)
    rgba.append(OBSTACLE_RGBA)
  n = len(pos)
  friction = np.array([STAIR_FRICTION] * (NUM_STEPS + 1) + [(1.0, 0.005, 0.0001)] * 2)
  boxes = {
    "pos": np.array(pos),
    "quat": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
    "size": np.array(size),
    "rgba": np.array(rgba),
    "friction": friction,
    # The rest as training's terrain boxes (MuJoCo's defaults).
    "condim": np.full(n, 3),
    "priority": np.zeros(n, dtype=int),
    "solmix": np.ones(n),
    "solref": np.tile([0.02, 1.0], (n, 1)),
    "solimp": np.tile([0.9, 0.95, 0.001, 0.5, 2.0], (n, 1)),
    "margin": np.zeros(n),
    "gap": np.zeros(n),
    "contype": np.ones(n, dtype=int),
    "conaffinity": np.ones(n, dtype=int),
  }
  heights, lower = rasterize(boxes["pos"], boxes["size"])
  arrays = {f"box_{k}": v for k, v in boxes.items()}
  arrays.update(
    heights=heights,
    heights_lower=lower,
    heights_resolution=np.array(MAP_RESOLUTION),
    floor_plane=np.array(True),
    tile_origin=np.zeros((1, 1, 3)),
    tile_terrain=np.array(["benchmark_stairs"]),
    tile_step_height=np.array([[RISE]]),
    tile_tread=np.array([[RUN]]),
  )
  return Terrain(arrays, label="JEPLO stair benchmark (scene_benchmark_stairs.xml)")


def rasterize(pos: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Height map of axis-aligned boxes on the z = 0 floor, as training's
  ``TerrainHeightMap.from_model``: a cell takes the highest top over its centre."""
  lower = np.array(MAP_LOWER)
  shape = np.ceil((np.array(MAP_UPPER) - lower) / MAP_RESOLUTION).astype(int)
  heights = np.zeros(shape, dtype=np.float32)  # the floor
  eps = 1e-6
  for p, s in zip(pos, size, strict=True):
    lo = np.ceil((p[:2] - s[:2] - lower) / MAP_RESOLUTION - 0.5 - eps).astype(int)
    hi = np.floor((p[:2] + s[:2] - lower) / MAP_RESOLUTION - 0.5 + eps).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, shape - 1)
    if (hi >= lo).all():
      window = heights[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
      np.maximum(window, p[2] + s[2], out=window)
  return heights, lower


def apply_contact(model: mujoco.MjModel, stair_friction: float | None = None) -> None:
  """JEPLO's foot friction (0.4, foot priority wins). With ``stair_friction``, the
  steps and landing take over their foot contacts with that friction; the rest
  of the contact (condim, solref, solimp) stays the feet's."""
  feet = [model.geom(n).id for n in sorted(FOOT_REGEX_NAMES)]
  model.geom_friction[feet, 0] = FOOT_FRICTION
  if stair_friction is None:
    return
  foot = feet[0]
  for k in range(NUM_STEPS + 1):
    g = model.geom(f"terrain_{k}").id
    model.geom_priority[g] = model.geom_priority[foot] + 1
    model.geom_friction[g] = model.geom_friction[foot]
    model.geom_friction[g, 0] = stair_friction
    model.geom_condim[g] = model.geom_condim[foot]
    model.geom_solref[g] = model.geom_solref[foot]
    model.geom_solimp[g] = model.geom_solimp[foot]


class YawHold:
  """JEPLO's ``ImuYawHold``: latches the IMU heading at the first forward command
  and returns the yaw rate request that holds it."""

  def __init__(
    self, kp: float = YAW_KP, kd: float = YAW_KD, max_wz: float = YAW_MAX_WZ
  ):
    self.kp, self.kd, self.max_wz = kp, kd, max_wz
    self.target: float | None = None

  def update(self, quat: np.ndarray, gyro_z: float, forward: float) -> float:
    if forward <= 0.05:
      self.target = None
      return 0.0
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    if self.target is None:
      self.target = yaw
    return self.correction(yaw, gyro_z, self.target)

  def correction(self, yaw: float, gyro_z: float, target: float) -> float:
    error = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
    return float(np.clip(self.kp * error - self.kd * gyro_z, -self.max_wz, self.max_wz))


def centering_vy(
  y: float, kp: float = CENTER_KP, max_vy: float = CENTER_MAX_VY
) -> float:
  """JEPLO's ``stair_centering_vy``: strafe toward the course centre line (y = 0),
  from the simulator's lateral position. Privileged: a diagnostic only."""
  return float(np.clip(-kp * y, -max_vy, max_vy))


def tilt_deg(xmat: np.ndarray) -> float:
  return math.degrees(math.acos(float(np.clip(xmat[8], -1.0, 1.0))))


class LandingScorer:
  """JEPLO's ``BoxAscent`` on the landing (``stair_landing_v1``). It reads the
  current state (positions and contacts after ``mj_forward``) and never acts."""

  CONTACT_WINDOW, HOLD, MAX_SAMPLE_GAP = 0.5, 0.2, 0.1
  MAX_TILT_DEG, MIN_CLEARANCE, TOP_TOLERANCE = 30.0, 0.16, 0.03
  CONTACT_DISTANCE, MIN_NORMAL_ALIGNMENT = 0.005, 0.7

  def __init__(self, model: mujoco.MjModel, top_geom: str = LANDING_GEOM):
    self.box = model.geom(top_geom).id
    if model.geom_type[self.box] != mujoco.mjtGeom.mjGEOM_BOX:
      raise ValueError(f"{top_geom} is not a box")
    self.size = model.geom_size[self.box].copy()
    self.base = model.body("base_link").id
    # FL, FR, RL, RR, as JEPLO's bit order.
    self.feet = np.array(
      [model.geom(f"{leg}_foot_collision").id for leg in ("FL", "FR", "RL", "RR")]
    )
    self.radius = model.geom_size[self.feet, 0]
    self.last_contact = np.full(4, -np.inf)
    self.candidate_since = -1.0
    self.last_sample = -1.0
    self.achieved_at = -1.0

  def _local(self, data: mujoco.MjData, world: np.ndarray) -> np.ndarray:
    r = data.geom_xmat[self.box].reshape(3, 3)
    return (world - data.geom_xpos[self.box]) @ r  # = R^T (world - origin)

  def update(self, data: mujoco.MjData, elapsed: float) -> bool:
    """Score one sample; True while the success conditions hold."""
    if elapsed < self.last_sample:
      raise ValueError("scoring time must be monotonic")
    if (
      self.last_sample >= 0 and elapsed - self.last_sample > self.MAX_SAMPLE_GAP + 1e-9
    ):
      self.candidate_since = -1.0
      self.last_contact[:] = -np.inf
    self.last_sample = elapsed
    sx, sy, sz = self.size

    p = self._local(data, data.geom_xpos[self.feet])
    on_top = (
      (np.abs(p[:, 0]) + self.radius <= sx)
      & (np.abs(p[:, 1]) + self.radius <= sy)
      & (p[:, 2] - self.radius >= sz - self.TOP_TOLERANCE)
    )
    ncon = data.ncon
    if ncon:
      geoms = data.contact.geom[:ncon]
      normal_top = data.geom_xmat[self.box].reshape(3, 3)[:, 2]
      for j in np.flatnonzero((geoms == self.box).any(axis=1)):
        c = data.contact[j]
        other = c.geom[1] if c.geom[0] == self.box else c.geom[0]
        hit = np.flatnonzero(self.feet == other)
        if not hit.size or c.dist > self.CONTACT_DISTANCE:
          continue
        z = self._local(data, c.pos)[2]
        alignment = abs(float(np.dot(c.frame[:3], normal_top)))
        if abs(z - sz) > self.TOP_TOLERANCE or alignment < self.MIN_NORMAL_ALIGNMENT:
          continue
        self.last_contact[hit[0]] = elapsed
    recent = elapsed - self.last_contact <= self.CONTACT_WINDOW + 1e-9

    base = self._local(data, data.xpos[self.base])
    candidate = bool(
      on_top.all()
      and recent.all()
      and abs(base[0]) <= sx
      and abs(base[1]) <= sy
      and base[2] - sz >= self.MIN_CLEARANCE
      and tilt_deg(data.xmat[self.base]) <= self.MAX_TILT_DEG
    )
    if not candidate:
      self.candidate_since = -1.0
    elif self.candidate_since < 0:
      self.candidate_since = elapsed
    hold = elapsed - self.candidate_since if candidate else 0.0
    if self.achieved_at < 0 and candidate and hold + 1e-9 >= self.HOLD:
      self.achieved_at = elapsed
    return candidate


def yaw_deg(quat: np.ndarray) -> float:
  w, x, y, z = quat
  return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def control_step(
  model: mujoco.MjModel, data: mujoco.MjData, policy: Go2Policy, command: np.ndarray
) -> None:
  policy.act(data, command)
  for _ in range(DECIMATION):
    mujoco.mj_step(model, data)
  mujoco.mj_forward(model, data)  # fresh sensors and contacts, as mjlab


def run_trials(job: tuple) -> list[dict]:
  """Trials of one policy at one speed (one worker process)."""
  label, policy_path, speed, trials, cfg = job
  terrain = benchmark_terrain()
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1  # one core per worker
  session = ort.InferenceSession(
    policy_path, options, providers=["CPUExecutionProvider"]
  )
  meta = session.get_modelmeta().custom_metadata_map
  model = build_model(meta["joint_names"].split(","), terrain)
  apply_contact(model, cfg["stair_friction"])
  data = mujoco.MjData(model)
  policy = Go2Policy(model, session, meta, noise=True, rng=None, terrain=terrain)
  gyro = model.sensor("imu_ang_vel")
  gyro_z = gyro.adr[0] + 2
  rows = []
  for trial in trials:
    # Paired across speeds: the same trial index draws the same noise stream.
    policy.rng = np.random.default_rng([cfg["seed"], trial])
    policy.origin = np.zeros(3)
    policy.reset(data)
    warmup_hold = YawHold()
    for _ in range(round(WARMUP_S / CONTROL_DT)):
      wz = 0.0
      if cfg["warmup_yaw_hold"]:  # not JEPLO's: steer back to the course heading
        yaw = math.radians(yaw_deg(data.qpos[3:7]))
        wz = warmup_hold.correction(yaw, data.sensordata[gyro_z], 0.0)
      control_step(model, data, policy, np.array([0.0, 0.0, wz]))
    row = {"policy": label, "command_mps": speed, "trial": trial}
    start = data.qpos[:3].copy()
    start_tilt = tilt_deg(data.xmat[model.body("base_link").id])
    start_yaw = yaw_deg(data.qpos[3:7])
    row["start_yaw_deg"] = round(start_yaw, 2)
    if (
      start[2] < START_MIN_Z
      or start_tilt > START_MAX_TILT_DEG
      or abs(start[0]) > START_MAX_XY
      or abs(start[1]) > START_MAX_XY
      or abs(start_yaw) > START_MAX_YAW_DEG
    ):
      rows.append({**row, **_result("invalid", start, data, 0.0, None)})
      continue
    rows.append({**row, **trial_after_warmup(model, data, policy, speed, cfg, gyro_z)})
  return rows


def trial_after_warmup(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  policy: Go2Policy,
  speed: float,
  cfg: dict,
  gyro_z: int,
) -> dict:
  """From GO to the outcome, sampled every control step (JEPLO: every 0.02 s)."""
  base = model.body("base_link").id
  scorer = LandingScorer(model)
  hold = YawHold() if cfg["yaw_hold"] else None
  start = data.qpos[:3].copy()
  elapsed, fall_s = 0.0, 0.0
  stats = {"max_tilt": 0.0, "max_climb": 0.0, "max_abs_y": 0.0, "max_abs_yaw": 0.0}
  terrain = policy.terrain
  while True:
    tilt = tilt_deg(data.xmat[base])
    if elapsed > 0:
      fall = data.xpos[base, 2] < FALL_Z or tilt > FALL_TILT_DEG
      fall_s = fall_s + CONTROL_DT if fall else 0.0
    stats["max_tilt"] = max(stats["max_tilt"], tilt)
    stats["max_climb"] = max(stats["max_climb"], float(terrain.ground(data.qpos[:2])))
    stats["max_abs_y"] = max(stats["max_abs_y"], abs(float(data.xpos[base, 1])))
    stats["max_abs_yaw"] = max(stats["max_abs_yaw"], abs(yaw_deg(data.qpos[3:7])))
    scorer.update(data, elapsed)
    if fall_s >= FALL_HOLD_S - 1e-9:
      outcome = "fall"
    elif abs(data.xpos[base, 1]) > CORRIDOR:
      outcome = "left_course"
    elif 0 <= scorer.achieved_at <= cfg["duration"] + 1e-9:
      outcome = "success"
    elif elapsed >= cfg["duration"] - 1e-9:
      outcome = "timeout"
    else:
      wz = hold.update(data.qpos[3:7], data.sensordata[gyro_z], speed) if hold else 0.0
      vy = centering_vy(float(data.xpos[base, 1])) if cfg["stair_centering"] else 0.0
      control_step(model, data, policy, np.array([speed, vy, wz]))
      elapsed += CONTROL_DT
      continue
    ascent = scorer.achieved_at if outcome == "success" else None
    return _result(outcome, start, data, elapsed, ascent, stats)


def _result(outcome, start, data, elapsed, ascent, stats=None) -> dict:
  stats = stats or {
    "max_tilt": 0.0,
    "max_climb": 0.0,
    "max_abs_y": 0.0,
    "max_abs_yaw": 0.0,
  }
  max_climb = stats["max_climb"]
  progress = float(data.qpos[0] - start[0])
  return {
    "outcome": outcome,
    "success": outcome == "success",
    "ascent_time_s": None if ascent is None else round(ascent, 3),
    "duration_s": round(elapsed, 3),
    "progress_m": round(progress, 3),
    "final_y_m": round(float(data.qpos[1]), 3),
    "max_climb_m": round(max_climb, 3),
    "steps_climbed": int(round(max_climb / RISE)),
    "mean_speed_mps": round(progress / elapsed, 3) if elapsed > 0 else 0.0,
    "max_tilt_deg": round(stats["max_tilt"], 1),
    # Drift: the largest distance from the centre line and from the course heading.
    "max_abs_y_m": round(stats["max_abs_y"], 3),
    "max_abs_yaw_deg": round(stats["max_abs_yaw"], 1),
    "start_x_m": round(float(start[0]), 3),
    "start_y_m": round(float(start[1]), 3),
    "scoring_rule": SCORING_RULE,
  }


def summarize(
  results: list[dict], labels: list[str], speeds: list[float]
) -> list[dict]:
  rows = []
  for label in labels:
    for speed in speeds:
      r = [x for x in results if x["policy"] == label and x["command_mps"] == speed]
      valid = [x for x in r if x["outcome"] != "invalid"]
      count = {o: sum(x["outcome"] == o for x in valid) for o in OUTCOMES}
      times = [x["ascent_time_s"] for x in valid if x["success"]]
      rows.append(
        {
          "policy": label,
          "command_mps": speed,
          "scoring_rule": SCORING_RULE,
          "attempted": len(r),
          "valid_trials": len(valid),
          "invalid_trials": len(r) - len(valid),
          "successes": count["success"],
          "success_rate": round(count["success"] / len(valid), 4) if valid else None,
          "falls": count["fall"],
          "left_course": count["left_course"],
          "timeouts": count["timeout"],
          "median_ascent_time_s": float(np.median(times)) if times else None,
          "median_steps_climbed": (
            float(np.median([x["steps_climbed"] for x in valid])) if valid else None
          ),
          "median_max_abs_y_m": (
            float(np.median([x["max_abs_y_m"] for x in valid])) if valid else None
          ),
          "median_max_abs_yaw_deg": (
            float(np.median([x["max_abs_yaw_deg"] for x in valid])) if valid else None
          ),
        }
      )
  return rows


OUTCOMES = ("success", "timeout", "left_course", "fall")


def plot(summary: list[dict], cfg: dict, out: Path) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  labels = list(dict.fromkeys(s["policy"] for s in summary))
  speeds = list(dict.fromkeys(s["command_mps"] for s in summary))
  colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, as stairs.png
  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  width = 0.8 / len(labels)
  panels = (
    ("success_rate", "Success (%)", 100.0, "{:.0f}%"),
    ("median_steps_climbed", "Median steps climbed (of 10)", 1.0, "{:.0f}"),
  )
  for ax, (key, title, scale, fmt) in zip(axes, panels, strict=True):
    for i, label in enumerate(labels):
      values = [
        next(s[key] for s in summary if s["policy"] == label and s["command_mps"] == v)
        for v in speeds
      ]
      x = np.arange(len(speeds)) + (i - (len(labels) - 1) / 2) * width
      y = [scale * (v or 0.0) for v in values]
      bars = ax.bar(
        x, y, width * 0.92, color=colors[i % 3], label=label, edgecolor="white", lw=2
      )
      for b, v in zip(bars, y, strict=True):
        ax.annotate(
          fmt.format(v),
          (b.get_x() + b.get_width() / 2, v),
          xytext=(0, 3),
          textcoords="offset points",
          ha="center",
          fontsize=9,
          color="#333333",
        )
    ax.set_xticks(np.arange(len(speeds)), [f"{v:g} m/s" for v in speeds])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, 112 if scale == 100.0 else NUM_STEPS * 1.12)
    ax.grid(True, axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
  handles, names = axes[0].get_legend_handles_labels()
  fig.legend(
    handles,
    names,
    frameon=False,
    loc="upper left",
    ncol=len(names),
    bbox_to_anchor=(0.005, 0.93),
  )
  friction = cfg["stair_friction"] or FOOT_FRICTION
  fig.suptitle(
    f"JEPLO ten-step stair benchmark ({SCORING_RULE}) in plain MuJoCo; "
    f"stair friction {friction:g}, {cfg['duration']:g} s deadline, "
    f"{cfg['trials']} trials per speed, yaw hold {'on' if cfg['yaw_hold'] else 'off'}"
    + (" (also in the warmup)" if cfg["warmup_yaw_hold"] else "")
    + (", stair centering (privileged diagnostic)" if cfg["stair_centering"] else "")
    + ".",
    fontsize=10,
    color="#666666",
    x=0.01,
    ha="left",
  )
  fig.tight_layout(rect=(0, 0, 1, 0.88))
  fig.savefig(out, dpi=130, facecolor="white")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--policy", nargs="+", required=True, metavar="LABEL=ONNX")
  parser.add_argument("--speeds", nargs="+", type=float, default=[0.8, 1.0])
  parser.add_argument("--repeats", type=int, default=100, help="trials per speed")
  parser.add_argument("--duration", type=float, default=16.0, help="deadline (s)")
  parser.add_argument(
    "--stair-friction",
    type=float,
    default=None,
    help="friction of the steps and landing (default: the feet's 0.4)",
  )
  parser.add_argument("--no-yaw-hold", action="store_true")
  parser.add_argument(
    "--warmup-yaw-hold",
    action="store_true",
    help="not in JEPLO: during the 2 s warmup, steer back to the course heading "
    "(for policies that turn while standing, such as mjlab's PPO)",
  )
  parser.add_argument(
    "--stair-centering",
    action="store_true",
    help="JEPLO's privileged diagnostic: command vy = clamp(-0.8 y, +-0.3) toward "
    "the centre line, from the simulator's position",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
  parser.add_argument("--chunk", type=int, default=10, help="trials per job")
  parser.add_argument("--out", help="output folder (default: by condition)")
  args = parser.parse_args()

  policies = dict(p.split("=", 1) for p in args.policy)
  cfg = {
    "duration": args.duration,
    "stair_friction": args.stair_friction,
    "yaw_hold": not args.no_yaw_hold,
    "warmup_yaw_hold": args.warmup_yaw_hold,
    "stair_centering": args.stair_centering,
    "seed": args.seed,
    "trials": args.repeats,
  }
  friction = args.stair_friction or FOOT_FRICTION
  condition = (
    f"friction{friction:g}_{args.duration:g}s_"
    + "-".join(f"{v:g}" for v in args.speeds)
    + ("_no-yaw-hold" if args.no_yaw_hold else "")
    + ("_warmup-hold" if args.warmup_yaw_hold else "")
    + ("_centering" if args.stair_centering else "")
    + (f"_seed{args.seed}" if args.seed else "")
  )
  out = Path(args.out or REPO_ROOT / "logs/go2_stairs/jeplo_benchmark" / condition)
  jobs = [
    (label, path, speed, range(i, min(i + args.chunk, args.repeats)), cfg)
    for label, path in policies.items()
    for speed in args.speeds
    for i in range(0, args.repeats, args.chunk)
  ]
  print(
    f"[INFO] {len(policies)} policies x {len(args.speeds)} speeds x {args.repeats} "
    f"trials on {args.workers} processes; {condition}"
  )
  results: list[dict] = []
  with ProcessPoolExecutor(args.workers) as pool:
    for i, rows in enumerate(pool.map(run_trials, jobs), 1):
      results += rows
      if i % 10 == 0 or i == len(jobs):
        print(f"[INFO] {i}/{len(jobs)} jobs done", flush=True)

  out.mkdir(parents=True, exist_ok=True)
  with open(out / "trials.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(results[0]))
    writer.writeheader()
    writer.writerows(results)
  summary = summarize(results, list(policies), args.speeds)
  with open(out / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
  config = {
    **cfg,
    "policies": policies,
    "speeds": args.speeds,
    "effective_stair_friction": friction,
    "foot_friction": FOOT_FRICTION,
    "scoring_rule": SCORING_RULE,
    "course": (
      f"{NUM_STEPS} steps, rise {RISE} m, run {RUN} m, width {2 * HALF_WIDTH} m, "
      f"landing {LANDING_LENGTH} m; first riser {COURSE_START} m ahead"
    ),
    "warmup_s": WARMUP_S,
    "simulator": f"MuJoCo {mujoco.__version__} (C, CPU)",
    "noise": "training, seeded per trial (paired across speeds)",
    "domain_randomization": "none (nominal robot)",
  }
  (out / "summary.json").write_text(
    json.dumps({"config": config, "summary": summary}, indent=2)
  )
  plot(summary, cfg, out / "jeplo_stairs.png")
  for s in summary:
    t = s["median_ascent_time_s"]
    print(
      f"  {s['policy']:10s} {s['command_mps']:.1f} m/s  success "
      f"{s['successes']}/{s['valid_trials']}  fall {s['falls']}  left {s['left_course']}"
      f"  timeout {s['timeouts']}  invalid {s['invalid_trials']}  median steps "
      f"{s['median_steps_climbed']:g}  ascent {f'{t:.1f} s' if t else '-'}"
    )
  print(f"[INFO] Wrote {out}/trials.csv, summary.csv, summary.json, jeplo_stairs.png")


if __name__ == "__main__":
  main()
