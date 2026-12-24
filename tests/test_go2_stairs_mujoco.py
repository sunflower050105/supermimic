"""The plain-MuJoCo stairs tools (``export_go2_stairs``, ``play_go2_mujoco``)
against the training code they mirror: the terrain, the height map and scan,
and the scan policy's ONNX."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

import pytest
import torch

mujoco = pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("mjlab")

from mjlab.scene import Scene  # noqa: E402

from supermimic.go2.config import Go2StairsCfg, Go2StairsTaskCfg  # noqa: E402
from supermimic.go2.env_cfg import go2_velocity_env_cfg  # noqa: E402
from supermimic.go2.terrain import (  # noqa: E402
  TerrainHeightMap,
  height_scan,
  num_scan_points,
  scan_offsets,
)
from supermimic.scripts import export_go2_stairs as export  # noqa: E402
from supermimic.scripts import play_go2_mujoco as play  # noqa: E402

JOINTS = [
  f"{leg}_{part}_joint"
  for leg in ("FL", "FR", "RL", "RR")
  for part in ("hip", "thigh", "calf")
]


def _terrain_ids(model):
  static = model.body_weldid[model.geom_bodyid] == 0
  collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
  return np.flatnonzero(static & collides)


@pytest.fixture(scope="module")
def stairs(tmp_path_factory):
  """A 3-row stairs terrain: the training scene model and the exported file."""
  task = Go2StairsTaskCfg(stairs=Go2StairsCfg(num_rows=3, height_scan=True))
  path = tmp_path_factory.mktemp("terrain") / "terrain.npz"
  export.export_terrain(task, path)
  env_cfg = go2_velocity_env_cfg(task)
  env_cfg.scene.num_envs = 1
  scene = Scene(env_cfg.scene, "cpu")
  return task, scene, scene.compile(), play.Terrain(path)


def test_viewer_terrain_matches_training_scene(stairs):
  _, _, train_model, terrain = stairs
  model = play.build_model(JOINTS, terrain)
  a, b = _terrain_ids(train_model), _terrain_ids(model)
  assert len(a) == len(b) == len(terrain.boxes["pos"])
  da, db = mujoco.MjData(train_model), mujoco.MjData(model)
  mujoco.mj_kinematics(train_model, da)
  mujoco.mj_kinematics(model, db)
  np.testing.assert_allclose(db.geom_xpos[b], da.geom_xpos[a], atol=1e-9)
  np.testing.assert_allclose(db.geom_xmat[b], da.geom_xmat[a], atol=1e-9)
  for field in (
    "geom_size",
    "geom_friction",
    "geom_solref",
    "geom_solimp",
    "geom_condim",
    "geom_priority",
    "geom_margin",
    "geom_gap",
    "geom_contype",
    "geom_conaffinity",
  ):
    np.testing.assert_allclose(
      getattr(model, field)[b], getattr(train_model, field)[a], err_msg=field
    )
  # The viewer's own model rasterizes to the same height map.
  heights = TerrainHeightMap.from_model(model, terrain.resolution).heights.numpy()
  np.testing.assert_array_equal(heights, terrain.heights.astype(np.float32))


def test_ground_matches_training_heightmap(stairs):
  _, _, train_model, terrain = stairs
  hmap = TerrainHeightMap.from_model(train_model, terrain.resolution)
  rng = np.random.default_rng(0)
  size = np.array(terrain.heights.shape) * terrain.resolution
  lo, hi = terrain.lower - 3.0, terrain.lower + size + 3.0
  xy = rng.uniform(lo, hi, (4000, 2))  # includes points off the map
  want = hmap.height(torch.tensor(xy, dtype=torch.float32)).numpy()
  # float32 in training: 4e-6 m of rounding at 30 m times a 10:1 step edge
  np.testing.assert_allclose(terrain.ground(xy), want, atol=1e-4)


def test_tiles_match_training_origins(stairs):
  task, scene, _, terrain = stairs
  origins = scene.terrain.terrain_origins.cpu().numpy()
  lo, hi = task.stairs.step_height
  for name, col in (("flat", 0), ("up", 1), ("down", 2)):
    for row in range(task.stairs.num_rows):
      origin, text = terrain.tile(name, row)
      np.testing.assert_allclose(origin, origins[row, col])
      if name != "flat":
        assert terrain.step_height[row, col] == pytest.approx(lo + (hi - lo) * row / 2)
        assert 0.24 <= terrain.tread[row, col] <= 0.36
        assert f"step {terrain.step_height[row, col]:.3f}" in text
  with pytest.raises(ValueError):
    terrain.tile("up", task.stairs.num_rows)


def test_scan_matches_training(stairs):
  task, _, train_model, terrain = stairs
  s = task.stairs
  offsets = play.scan_offsets(np.array(s.scan_size), s.scan_resolution)
  np.testing.assert_allclose(
    offsets, scan_offsets(s.scan_size, s.scan_resolution).numpy(), atol=1e-6
  )
  assert len(offsets) == num_scan_points(s.scan_size, s.scan_resolution)
  hmap = TerrainHeightMap.from_model(train_model, s.heightmap_resolution)
  rng = np.random.default_rng(1)
  origins = terrain.origins.reshape(-1, 3)
  for k in range(20):
    pos = origins[k % len(origins)] + [*rng.uniform(-3, 3, 2), rng.uniform(0.2, 0.5)]
    yaw, pitch, roll = rng.uniform(-math.pi, math.pi), *rng.uniform(-0.5, 0.5, 2)
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, np.array([roll, pitch, yaw]), "XYZ")
    got, points = play.height_scan(terrain, pos, quat, offsets, 2.0)
    want = height_scan(
      hmap,
      torch.tensor(pos, dtype=torch.float32)[None],
      torch.tensor(quat, dtype=torch.float32)[None],
      torch.tensor(offsets, dtype=torch.float32),
    )[0].numpy()
    np.testing.assert_allclose(got, want, atol=1e-4)
    unclipped = np.abs(got) < 2.0
    np.testing.assert_allclose(points[unclipped, 2], pos[2] - got[unclipped], atol=1e-9)


def _reference_onnx(path):
  """A stand-in for a training-exported ONNX: only its metadata is read."""
  graph = onnx.helper.make_graph(
    [onnx.helper.make_node("Identity", ["x"], ["y"])],
    "ref",
    [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
    [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
  )
  model = onnx.helper.make_model(graph)
  meta = {
    "joint_names": ",".join(JOINTS),
    "default_joint_pos": ",".join(["0.100,0.900,-1.800", "-0.100,0.900,-1.800"] * 2),
    "joint_stiffness": ",".join(["20.000,20.000,40.000"] * 4),
    "joint_damping": ",".join(["1.000,1.000,2.000"] * 4),
    "action_scale": ",".join(["0.294,0.294,0.281"] * 4),
    "observation_names": "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command",
    "observation_history_lengths": "10,10,10,10,10,1",
    "command_names": "twist",
  }
  for k, v in meta.items():
    model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
  onnx.save(model, str(path))


def test_scan_policy_onnx_runs_in_the_viewer(stairs, tmp_path):
  task, _, _, terrain = stairs
  saved = {
    "task_cfg": asdict(task),
    "runner_cfg": {
      "history_length": 10,
      "latent_dim": 8,
      "actor_hidden_dims": [64, 32],
      "encoder_hidden_dims": [32],
      "critic_hidden_dims": [16],
      "dynamics_hidden_dims": [16],
      "termination_softness": 0.05,
    },
  }
  saved = json.loads(json.dumps(saved))
  num_scan = num_scan_points(task.stairs.scan_size, task.stairs.scan_resolution)
  actor = export.build_actor(saved, len(JOINTS), num_scan)
  torch.save(actor.state_dict(), tmp_path / "actor.pt")
  _reference_onnx(tmp_path / "ref.onnx")

  # export_policy itself checks the ONNX against the torch actor.
  path = export.export_policy(tmp_path, task, saved, tmp_path / "ref.onnx")
  session, meta = play.load_policy(path)
  assert meta["observation_names"].endswith(",command,terrain_scan")
  assert meta["joint_names"] == ",".join(JOINTS)

  model = play.build_model(JOINTS, terrain)
  data = mujoco.MjData(model)
  policy = play.Go2Policy(
    model, session, meta, noise=False, rng=np.random.default_rng(0), terrain=terrain
  )
  assert policy.num_scan == num_scan
  policy.origin, _ = terrain.tile("up", 1)
  policy.reset(data)
  policy.act(data, np.array([0.5, 0.0, 0.0]))
  # The robot spawns 0.33 m above the pit floor: the scan reads that height
  # at the points on the centre platform.
  scan = policy.scan(data)
  assert np.median(scan) == pytest.approx(0.33, abs=1e-3)
  assert np.isfinite(data.ctrl).all()


def test_blind_export_drops_a_scan_reference(stairs, tmp_path):
  task, _, _, _ = stairs
  saved = json.loads(
    json.dumps(
      {
        "task_cfg": asdict(task),
        "runner_cfg": {
          "history_length": 10,
          "latent_dim": 8,
          "actor_hidden_dims": [32],
          "encoder_hidden_dims": [16],
          "critic_hidden_dims": [16],
          "dynamics_hidden_dims": [16],
          "termination_softness": 0.05,
        },
      }
    )
  )
  _reference_onnx(tmp_path / "ref.onnx")
  scan_run, blind_run = tmp_path / "scan", tmp_path / "blind"
  for run, scan in ((scan_run, True), (blind_run, False)):
    run.mkdir()
    n = (
      num_scan_points(task.stairs.scan_size, task.stairs.scan_resolution) if scan else 0
    )
    torch.save(export.build_actor(saved, len(JOINTS), n).state_dict(), run / "actor.pt")
  scan_onnx = export.export_policy(scan_run, task, saved, tmp_path / "ref.onnx")

  blind_task = Go2StairsTaskCfg(stairs=Go2StairsCfg(num_rows=3, height_scan=False))
  path = export.export_policy(blind_run, blind_task, saved, scan_onnx)
  _, meta = play.load_policy(path)
  assert not any(k.startswith("scan_") for k in meta)
  assert meta["observation_names"].endswith(",actions,command")
  assert meta["observation_history_lengths"] == "10,10,10,10,10,1"
  assert export.EXPORT_MARK in meta["run_path"]
