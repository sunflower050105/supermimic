"""``eval_go2_jeplo_stairs`` against what it reproduces: JEPLO's stair course
(``scene_benchmark_stairs.xml``), its IMU yaw hold (``test_imu_yaw_hold.cpp``),
its landing scorer (``box_ascent.h``) and foot friction, and training's height map."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from supermimic.scripts import eval_go2_jeplo_stairs as jeplo  # noqa: E402
from supermimic.scripts import play_go2_mujoco as play  # noqa: E402

JOINTS = [
  f"{leg}_{part}_joint"
  for leg in ("FL", "FR", "RL", "RR")
  for part in ("hip", "thigh", "calf")
]
DEFAULT_Q = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2)
JEPLO_ROOT = Path(os.environ.get("JEPLO_ROOT", play.REPO_ROOT.parent / "JEPLO-main"))
SCENE = (
  JEPLO_ROOT / "deployment/unitree_mujoco/unitree_robots/go2/scene_benchmark_stairs.xml"
)


@pytest.fixture(scope="module")
def course():
  terrain = jeplo.benchmark_terrain()
  model = play.build_model(JOINTS, terrain)
  return terrain, model


def _floats(text: str) -> np.ndarray:
  return np.array([float(v) for v in text.split()])


@pytest.mark.skipif(not SCENE.exists(), reason="JEPLO checkout not found (JEPLO_ROOT)")
def test_course_matches_the_jeplo_scene(course):
  terrain, _ = course
  world = ET.parse(SCENE).getroot().find("worldbody")
  body = next(b for b in world.findall("body") if b.get("name") == "benchmark_stairs")
  # The switcher puts the body 3.0 m ahead of the robot, which starts at the origin.
  origin = _floats(body.get("pos"))
  assert origin[0] == pytest.approx(jeplo.COURSE_START) and origin[1] == 0.0
  geoms = body.findall("geom")
  loose = [g for g in world.findall("geom") if g.get("type") == "box"]
  assert [g.get("name") for g in geoms][-1] == "benchmark_stair_landing"
  assert len(geoms) == jeplo.NUM_STEPS + 1 and len(loose) == len(jeplo.OBSTACLES)
  want_pos = [origin + _floats(g.get("pos")) for g in geoms] + [
    _floats(g.get("pos")) for g in loose
  ]
  want_size = [_floats(g.get("size")) for g in geoms + loose]
  np.testing.assert_allclose(terrain.boxes["pos"], want_pos, atol=1e-9)
  np.testing.assert_allclose(terrain.boxes["size"], want_size, atol=1e-9)
  # The landing's scorer target is the scene's benchmark_stair_landing.
  assert jeplo.LANDING == len(geoms) - 1
  assert all(g.get("friction") == "3.0 0.005 0.0001" for g in geoms)


def test_height_map_matches_training_rasterizer(course):
  torch = pytest.importorskip("torch")
  from supermimic.go2.terrain import TerrainHeightMap

  terrain, _ = course
  # Training's rasterizer takes boxes only: the floor plane becomes a box that
  # spans the map exactly.
  spec = mujoco.MjSpec()
  lower, upper = np.array(jeplo.MAP_LOWER), np.array(jeplo.MAP_UPPER)
  floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX)
  floor.pos = [*(lower + upper) / 2, -0.5]
  floor.size = [*(upper - lower) / 2, 0.5]
  for p, s in zip(terrain.boxes["pos"], terrain.boxes["size"], strict=True):
    box = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX)
    box.pos, box.size = p, s
  hm = TerrainHeightMap.from_model(spec.compile(), jeplo.MAP_RESOLUTION)
  np.testing.assert_allclose(hm.lower.numpy(), terrain.lower, atol=1e-6)
  np.testing.assert_array_equal(hm.heights.numpy(), terrain.heights.astype(np.float32))
  # And the viewer's lookup reads the course: step k's tread is 0.2 k high.
  xy = np.array([[jeplo.COURSE_START + jeplo.RUN * (k + 0.5), 0.0] for k in range(10)])
  np.testing.assert_allclose(terrain.ground(xy), 0.2 * np.arange(1, 11), atol=1e-6)
  got = hm.height(torch.as_tensor(xy, dtype=torch.float32)).numpy()
  np.testing.assert_allclose(got, terrain.ground(xy), atol=1e-5)


def _at_yaw(hold, yaw, forward=0.8, gyro_z=0.0):
  return hold.update([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], gyro_z, forward)


def test_yaw_hold_matches_jeplo():
  """test_imu_yaw_hold.cpp, case by case."""
  hold = jeplo.YawHold()
  assert _at_yaw(hold, 0.4) == pytest.approx(0.0, abs=1e-6)
  assert _at_yaw(hold, 0.7) == pytest.approx(-0.6, abs=1e-6)  # error -0.3, kp 2
  assert _at_yaw(hold, 0.7, gyro_z=0.4) < _at_yaw(hold, 0.7)  # damping
  assert _at_yaw(hold, 1.2) == -1.0  # bounded
  assert _at_yaw(hold, 1.2, forward=0.0) == 0.0  # stop releases the reference
  assert _at_yaw(hold, -0.6) == pytest.approx(0.0, abs=1e-6)  # next start relatches
  wrap = jeplo.YawHold()
  _at_yaw(wrap, math.pi - 0.02)
  assert _at_yaw(wrap, -math.pi + 0.02) == pytest.approx(2 * -0.04, abs=1e-4)


def _stand(model, data, base_xyz, seconds, scorer=None, step=True):
  """Hold the default pose from ``base_xyz``; feed the scorer every 0.02 s."""
  mujoco.mj_resetData(model, data)
  data.qpos[:3] = base_xyz
  adr = [model.joint(n).qposadr[0] for n in JOINTS]
  data.qpos[adr] = DEFAULT_Q
  data.ctrl[[model.actuator(n).id for n in JOINTS]] = DEFAULT_Q
  mujoco.mj_forward(model, data)
  states = []
  for k in range(round(seconds / play.CONTROL_DT) + 1):
    if scorer is not None:
      states.append(scorer.update(data, k * play.CONTROL_DT))
    if step:
      for _ in range(play.DECIMATION):
        mujoco.mj_step(model, data)
      mujoco.mj_forward(model, data)
  return states


LANDING_X = jeplo.COURSE_START + jeplo.RUN * jeplo.NUM_STEPS + jeplo.LANDING_LENGTH / 2
TOP = jeplo.RISE * jeplo.NUM_STEPS


def test_scorer_accepts_a_robot_standing_on_the_landing(course):
  _, model = course
  data = mujoco.MjData(model)
  scorer = jeplo.LandingScorer(model)
  states = _stand(model, data, [LANDING_X, 0.0, TOP + 0.33], 1.0, scorer)
  assert states[-1]
  assert 0.2 <= scorer.achieved_at <= 1.0


def test_scorer_rejects_airborne_and_straddling_robots(course):
  _, model = course
  data = mujoco.MjData(model)
  # Over the landing but in the air: no foot contact, never a success.
  scorer = jeplo.LandingScorer(model)
  _stand(model, data, [LANDING_X, 0.0, TOP + 0.6], 1.0, scorer, step=False)
  assert scorer.achieved_at < 0
  # Front feet on the landing, rear feet on step 10.
  scorer = jeplo.LandingScorer(model)
  edge = jeplo.COURSE_START + jeplo.RUN * jeplo.NUM_STEPS
  _stand(model, data, [edge + 0.05, 0.0, TOP + 0.33], 1.0, scorer)
  assert scorer.achieved_at < 0
  # Too close to the side edge: the outer feet are off the footprint.
  scorer = jeplo.LandingScorer(model)
  _stand(model, data, [LANDING_X, jeplo.HALF_WIDTH - 0.08, TOP + 0.33], 1.0, scorer)
  assert scorer.achieved_at < 0


def test_scorer_resets_the_hold_after_a_sample_gap(course):
  _, model = course
  data = mujoco.MjData(model)
  _stand(model, data, [LANDING_X, 0.0, TOP + 0.33], 1.0)  # settled on the landing
  scorer = jeplo.LandingScorer(model)
  for t in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
    assert scorer.update(data, t)  # candidate, but held 0.12 s only
  assert scorer.update(data, 0.25)  # a 0.13 s gap clears contacts and the hold...
  assert scorer.achieved_at < 0  # ...so 0.25 s of candidacy does not count
  for t in (0.27, 0.29, 0.31, 0.33, 0.35, 0.37, 0.39, 0.41, 0.43, 0.45):
    scorer.update(data, t)
  assert scorer.achieved_at == pytest.approx(0.45)


def _contact_friction(model, data, geom):
  feet = {model.geom(f"{leg}_foot_collision").id for leg in ("FL", "FR", "RL", "RR")}
  mu = [
    data.contact.friction[j, 0]
    for j in range(data.ncon)
    if geom in data.contact.geom[j] and feet & set(data.contact.geom[j])
  ]
  assert mu, "no foot contact"
  return set(np.round(mu, 6))


def test_friction_is_jeplos(course):
  terrain, _ = course
  landing_xyz = [LANDING_X, 0.0, TOP + 0.33]
  for stair, want_stair in ((None, 0.4), (1.0, 1.0)):
    model = play.build_model(JOINTS, terrain)
    jeplo.apply_contact(model, stair)
    data = mujoco.MjData(model)
    _stand(model, data, landing_xyz, 0.3)
    landing = model.geom(jeplo.LANDING_GEOM).id
    assert _contact_friction(model, data, landing) == {want_stair}
    _stand(model, data, [0.0, 0.0, 0.33], 0.3)  # the floor keeps the feet's 0.4
    assert _contact_friction(model, data, model.geom("floor").id) == {0.4}


def _still_policy(path):
  """A blind policy that always outputs zero (hold the default pose)."""
  num_in = 10 * (3 + 3 + 3 * 12) + 3
  zeros = onnx.numpy_helper.from_array(np.zeros((num_in, 12), np.float32), "w")
  graph = onnx.helper.make_graph(
    [onnx.helper.make_node("MatMul", ["obs", "w"], ["actions"])],
    "still",
    [onnx.helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, num_in])],
    [onnx.helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 12])],
    [zeros],
  )
  model = onnx.helper.make_model(
    graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
  )
  model.ir_version = 8
  meta = {
    "joint_names": ",".join(JOINTS),
    "default_joint_pos": ",".join(f"{q:.3f}" for q in DEFAULT_Q),
    "joint_stiffness": ",".join(["20.000,20.000,40.000"] * 4),
    "joint_damping": ",".join(["1.000,1.000,2.000"] * 4),
    "action_scale": ",".join(["0.294,0.294,0.281"] * 4),
    "observation_names": "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command",
    "observation_history_lengths": "10,10,10,10,10,1",
  }
  for k, v in meta.items():
    model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
  onnx.save(model, str(path))


@pytest.mark.parametrize("warmup_yaw_hold", [False, True])  # with centering too
def test_a_standing_robot_times_out(tmp_path, warmup_yaw_hold):
  _still_policy(tmp_path / "still.onnx")
  cfg = {
    "duration": 1.0,
    "stair_friction": None,
    "yaw_hold": True,
    "warmup_yaw_hold": warmup_yaw_hold,
    "stair_centering": warmup_yaw_hold,
    "seed": 0,
  }
  rows = jeplo.run_trials(("still", str(tmp_path / "still.onnx"), 0.8, range(2), cfg))
  assert [r["outcome"] for r in rows] == ["timeout", "timeout"]
  assert all(r["steps_climbed"] == 0 and abs(r["progress_m"]) < 0.1 for r in rows)
  assert all(r["duration_s"] == pytest.approx(1.0) for r in rows)
  assert all(r["max_abs_y_m"] < 0.1 and r["max_abs_yaw_deg"] < 5 for r in rows)
  summary = jeplo.summarize(rows, ["still"], [0.8])
  assert summary[0]["valid_trials"] == 2 and summary[0]["success_rate"] == 0.0


def test_centering_matches_jeplo():
  """run.py's stair_centering_vy with its defaults (kp 0.8, limit 0.3)."""
  assert jeplo.centering_vy(0.2) == pytest.approx(-0.16)
  assert jeplo.centering_vy(-0.1) == pytest.approx(0.08)
  assert jeplo.centering_vy(0.6) == -0.3
  assert jeplo.centering_vy(-0.6) == 0.3
