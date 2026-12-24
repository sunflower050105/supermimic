"""Export a Go2 stairs run for the plain-MuJoCo viewer (``play_go2_mujoco.py``).

  python src/supermimic/scripts/export_go2_stairs.py --run logs/go2_stairs/<time>

Writes into the run folder:

- ``terrain.npz``: the training terrain, built by mjlab from the run's stairs
  config (the same seed, so the same boxes): every terrain box with its pose,
  size, contact parameters and colour; the height map the scan reads
  (``TerrainHeightMap``, as in training); and each tile's spawn origin, type,
  step height and tread. The PPO baseline trains on the same default terrain.
- ``policy_velocity.onnx``, if the run has none: training exports none for the
  height-scan run. The graph is training's ``cat(history, command[, scan]) ->
  action``. The robot metadata (joints, gains, action scale, observation
  layout) is copied from a training-exported ONNX (``--metadata-from``). For
  the scan run the scan layout is added.

It needs no simulator env and runs on the CPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab
import mjlab.tasks  # noqa: F401  (registers mjlab tasks before supermimic.tasks loads)
import mujoco
import numpy as np
import onnx
import torch
import tyro
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.scene import Scene

from supermimic.go2.config import Go2StairsTaskCfg
from supermimic.go2.env_cfg import go2_velocity_env_cfg
from supermimic.go2.runner import TASK_NAME, _no_motion_goal
from supermimic.go2.terrain import (
  FLAT,
  STAIRS_DOWN,
  STAIRS_UP,
  TerrainHeightMap,
  num_scan_points,
)
from supermimic.models import MultiEncoderAE
from supermimic.runners.exporter import _export_module, _SingleEncoderOnnx
from supermimic.scripts.eval_go2_stairs import _ARCH_FIELDS, _task_from_json, _tuplify
from supermimic.tasks.task_spec import TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[3]
TERRAINS = (FLAT, STAIRS_UP, STAIRS_DOWN)
"""Column order of ``go2.terrain.stairs_terrain_cfg``."""
EXPORT_MARK = "exported by export_go2_stairs.py"
SCAN_CLIP = 2.0
"""``go2.terrain.height_scan``'s default clip."""


@dataclass
class ExportStairsCfg:
  run: str
  """A ``logs/go2_stairs/<time>`` run folder (``go2_cfg.json`` + ``actor.pt``)."""
  metadata_from: str | None = None
  """A training-exported ``policy_velocity.onnx`` to copy the robot metadata
  from; default: the run's own, else the newest under ``logs/``."""
  terrain_only: bool = False
  overwrite: bool = False
  """Replace an existing ``policy_velocity.onnx``."""


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------


def _tile_treads(heights: np.ndarray, lower: np.ndarray, res: float, origin, half):
  """Step height and tread along +x from a tile's centre, read off the map."""
  x = np.arange(origin[0], origin[0] + half, res / 2)
  ix = np.clip(
    ((x - lower[0]) / res - 0.5).round().astype(int), 0, heights.shape[0] - 1
  )
  iy = int(np.clip(round((origin[1] - lower[1]) / res - 0.5), 0, heights.shape[1] - 1))
  profile = heights[ix, iy]
  edges = np.flatnonzero(np.abs(np.diff(profile)) > 1e-3)
  if len(edges) < 2:
    return 0.0, 0.0, 0
  rises = np.abs(np.diff(profile))[edges]
  return float(np.median(rises)), float(np.median(np.diff(x[edges]))), len(edges)


def export_terrain(task: Go2StairsTaskCfg, out: Path) -> None:
  stairs = task.stairs
  env_cfg = go2_velocity_env_cfg(task)
  env_cfg.scene.num_envs = 1
  scene = Scene(env_cfg.scene, "cpu")
  model = scene.compile()
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)

  static = model.body_weldid[model.geom_bodyid] == 0
  collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
  ids = np.flatnonzero(static & collides)
  assert (model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX).all()
  quat = np.empty((len(ids), 4))
  for k, g in enumerate(ids):
    mujoco.mju_mat2Quat(quat[k], data.geom_xmat[g])

  heightmap = TerrainHeightMap.from_model(model, stairs.heightmap_resolution)
  heights = heightmap.heights.numpy()
  lower = heightmap.lower.numpy()
  origins = scene.terrain.terrain_origins.cpu().numpy()  # (rows, cols, 3)
  lo, hi = stairs.step_height
  rows = stairs.num_rows
  step = np.zeros((rows, len(TERRAINS)))
  tread = np.zeros((rows, len(TERRAINS)))
  for r in range(rows):
    for c in range(len(TERRAINS)):
      if TERRAINS[c] == FLAT:
        continue
      step[r, c] = lo + (hi - lo) * r / max(rows - 1, 1)
      _, tread[r, c], _ = _tile_treads(
        heights, lower, heightmap.resolution, origins[r, c], stairs.tile_size / 2
      )

  np.savez_compressed(
    out,
    box_pos=data.geom_xpos[ids],
    box_quat=quat,
    box_size=model.geom_size[ids],
    box_rgba=model.geom_rgba[ids],
    box_friction=model.geom_friction[ids],
    box_condim=model.geom_condim[ids],
    box_priority=model.geom_priority[ids],
    box_solmix=model.geom_solmix[ids],
    box_solref=model.geom_solref[ids],
    box_solimp=model.geom_solimp[ids],
    box_margin=model.geom_margin[ids],
    box_gap=model.geom_gap[ids],
    box_contype=model.geom_contype[ids],
    box_conaffinity=model.geom_conaffinity[ids],
    heights=heights,
    heights_lower=lower,
    heights_resolution=np.float64(heightmap.resolution),
    tile_origin=origins,
    tile_terrain=np.array(TERRAINS),
    tile_step_height=step,
    tile_tread=tread,
    tile_size=np.float64(stairs.tile_size),
  )
  print(
    f"[INFO] {out}: {len(ids)} boxes, height map {heights.shape} at "
    f"{heightmap.resolution} m, {rows} x {len(TERRAINS)} tiles"
  )
  for c, name in enumerate(TERRAINS):
    if name != FLAT:
      print(f"  {name:11s} step " + " ".join(f"{h:.3f}" for h in step[:, c]))
      print(f"  {'':11s} tread " + " ".join(f"{t:.3f}" for t in tread[:, c]))


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _reference_onnx(run: Path, given: str | None) -> Path:
  if given:
    return Path(given)
  candidates = [run / "policy_velocity.onnx"] + sorted(
    (REPO_ROOT / "logs").glob("go2_*/*/policy_velocity.onnx"),
    key=lambda p: -p.stat().st_mtime,
  )
  # Training's own exports only: this script's carry its marker in run_path.
  found = [
    p
    for p in candidates
    if p.exists() and EXPORT_MARK not in _metadata(p).get("run_path", "")
  ]
  if not found:
    raise SystemExit("no training-exported policy_velocity.onnx; pass --metadata-from")
  return found[0]


def _metadata(path: Path) -> dict[str, str]:
  return {p.key: p.value for p in onnx.load(str(path)).metadata_props}


def _term_widths(num_actions: int) -> list[int]:
  """``Go2VelocityRepresentation.proprio_term_widths``: gravity, angular
  velocity, joint positions, joint velocities, last action (12 joints)."""
  return [3, 3, num_actions, num_actions, num_actions]


def build_actor(saved: dict, num_actions: int, num_scan: int) -> MultiEncoderAE:
  """The run's actor, as ``Go2VelocityRunner._init_policy`` builds it."""
  arch = {k: _tuplify(saved["runner_cfg"][k]) for k in _ARCH_FIELDS}
  spec = TaskSpec(
    name=TASK_NAME, goal_dim=3 + num_scan, extract_training_goal=_no_motion_goal
  )
  return MultiEncoderAE(
    obs_dim=sum(_term_widths(num_actions)),
    action_dim=num_actions,
    task_specs=[spec],
    slot_mix={TASK_NAME: 1.0},
    latent_dim=arch["latent_dim"],
    hidden_dims=arch["actor_hidden_dims"],
    latent_bc_weight=0.0,
    history_length=arch["history_length"],
    encoder_hidden_dims=arch["encoder_hidden_dims"],
  )


def export_policy(run: Path, task: Go2StairsTaskCfg, saved: dict, ref: Path) -> Path:
  # Copied as stored (strings), so nothing is re-rounded; any scan layout of the
  # reference is dropped and rebuilt below for this run.
  meta: dict = {k: v for k, v in _metadata(ref).items() if not k.startswith("scan_")}
  if meta["observation_names"].endswith(",terrain_scan"):
    meta["observation_names"] = meta["observation_names"].rsplit(",", 1)[0]
    meta["observation_history_lengths"] = meta["observation_history_lengths"].rsplit(
      ",", 1
    )[0]
  num_actions = len(meta["joint_names"].split(","))
  stairs = task.stairs
  num_scan = (
    num_scan_points(stairs.scan_size, stairs.scan_resolution)
    if stairs.height_scan
    else 0
  )
  actor = build_actor(saved, num_actions, num_scan)
  actor.load_state_dict(torch.load(run / "actor.pt", map_location="cpu"))
  actor.eval()
  wrapper = _SingleEncoderOnnx(actor, TASK_NAME, _term_widths(num_actions))
  path = Path(
    _export_module(
      wrapper,
      (torch.zeros(1, wrapper.input_size),),
      ["obs"],
      ["actions"],
      str(run),
      "policy_velocity.onnx",
    )
  )

  meta["run_path"] = f"{run.name} ({EXPORT_MARK})"
  if num_scan:
    meta["observation_names"] += ",terrain_scan"
    meta["observation_history_lengths"] += ",1"
    meta["scan_size"] = ",".join(str(s) for s in stairs.scan_size)
    meta["scan_resolution"] = str(stairs.scan_resolution)
    meta["scan_clip"] = str(SCAN_CLIP)
    meta["scan_heightmap_resolution"] = str(stairs.heightmap_resolution)
    meta["scan_layout"] = (
      "x-major grid in the heading frame (x forward, y left); "
      "value = base z - ground z, clipped"
    )
  attach_metadata_to_onnx(str(path), meta)

  # The graph must match the torch actor it came from.
  import onnxruntime as ort

  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  err = 0.0
  for _ in range(8):  # the graph takes one observation at a time
    x = torch.randn(1, wrapper.input_size)
    with torch.no_grad():
      want = wrapper(x).numpy()
    got = session.run(None, {"obs": x.numpy()})[0]
    err = max(err, float(np.abs(got - want).max()))
  assert err < 1e-4, f"ONNX differs from torch by {err}"
  print(
    f"[INFO] {path}: input {wrapper.input_size} (history "
    f"{wrapper.hist_size} + command 3 + scan {num_scan}); ONNX vs torch {err:.1e}; "
    f"robot metadata from {ref}"
  )
  return path


def main() -> None:
  args = tyro.cli(ExportStairsCfg, config=mjlab.TYRO_FLAGS)
  run = Path(args.run)
  saved = json.loads((run / "go2_cfg.json").read_text())
  task = _task_from_json(saved["task_cfg"])
  export_terrain(task, run / "terrain.npz")
  if args.terrain_only:
    return
  onnx_path = run / "policy_velocity.onnx"
  if onnx_path.exists() and not args.overwrite:
    print(f"[INFO] {onnx_path} exists (training's export); kept")
    return
  ref = _reference_onnx(run, args.metadata_from)
  export_policy(run, task, saved, ref)


if __name__ == "__main__":
  main()
