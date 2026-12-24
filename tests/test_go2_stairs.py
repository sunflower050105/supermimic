"""Tests for the Go2 stairs task: terrain, height map, foot kinematics, the
terrain representation, the imagined env with a scan, and the env configs.
Needs mjlab + mujoco, no GPU."""

from __future__ import annotations

import math

import pytest
import torch

mujoco = pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

from mjlab.terrains.terrain_entity import TerrainEntity, TerrainEntityCfg  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from supermimic.go2 import mdp as go2_mdp  # noqa: E402
from supermimic.go2 import velocity_terms as vt  # noqa: E402
from supermimic.go2.config import Go2StairsCfg, Go2StairsTaskCfg  # noqa: E402
from supermimic.go2.env_cfg import (  # noqa: E402
  COMMAND_NAME,
  PPO_HISTORY_LENGTH,
  go2_ppo_env_cfg,
  go2_velocity_env_cfg,
  root_pos_w,
)
from supermimic.go2.representation import (  # noqa: E402
  FootKinematics,
  Go2TerrainRepresentation,
  make_go2_representation,
)
from supermimic.go2.robot import FOOT_RADIUS, FOOT_SITE_NAMES, get_spec  # noqa: E402
from supermimic.go2.terrain import (  # noqa: E402
  STAIRS_DOWN,
  STAIRS_UP,
  TerrainHeightMap,
  height_scan,
  num_scan_points,
  scan_offsets,
  stairs_terrain_cfg,
)
from supermimic.go2.wm_env import Go2VelocityWorldModelEnv  # noqa: E402
from supermimic.models import Dynamics  # noqa: E402
from supermimic.sim_context import (  # noqa: E402
  EncoderBiasSpec,
  FootFrictionSpec,
  SimContext,
)

NUM_JOINTS = 12
FULL_STATE_DIM = 13 + 2 * NUM_JOINTS
DT = 0.02
SMALL_STAIRS = Go2StairsCfg(num_rows=3, border_width=2.0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def terrain():
  """A 3-row stairs grid compiled on the CPU: (entity, model)."""
  entity = TerrainEntity(
    TerrainEntityCfg(
      terrain_type="generator", terrain_generator=stairs_terrain_cfg(SMALL_STAIRS)
    ),
    device="cpu",
  )
  return entity, entity.spec.compile()


@pytest.fixture(scope="module")
def heightmap(terrain):
  return TerrainHeightMap.from_model(terrain[1], SMALL_STAIRS.heightmap_resolution)


@pytest.fixture(scope="module")
def go2():
  """The Go2 alone: (model, feet kinematics)."""
  model = get_spec().compile()
  hinges = [
    j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  feet = FootKinematics(
    model,
    torch.arange(1, model.nbody),
    torch.tensor([int(model.jnt_qposadr[j]) for j in hinges]),
    [model.site(name).id for name in FOOT_SITE_NAMES],
  )
  return model, feet


def _random_quat(n: int, gen: torch.Generator) -> torch.Tensor:
  q = torch.randn(n, 4, generator=gen)
  return q / q.norm(dim=-1, keepdim=True)


def _standing_state(batch: int, root_z: float = 5.0) -> torch.Tensor:
  """Default pose, upright, at an arbitrary world height (on top of stairs)."""
  state = torch.zeros(batch, FULL_STATE_DIM)
  state[:, 0] = torch.linspace(-1.0, 1.0, batch)
  state[:, 2] = root_z
  state[:, 3] = 1.0
  default = torch.tensor([0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2)
  state[:, 7 : 7 + NUM_JOINTS] = default
  return state


def _sim_context() -> SimContext:
  bias = EncoderBiasSpec()
  bias.dim = NUM_JOINTS
  return SimContext(
    [FootFrictionSpec(), bias], [(0.3, 1.2)] + [(-0.01, 0.01)] * NUM_JOINTS
  )


def _terrain_rep(go2, heightmap, scan: bool) -> Go2TerrainRepresentation:
  stairs = Go2StairsCfg(height_scan=scan)
  rep = make_go2_representation(
    FULL_STATE_DIM, NUM_JOINTS, DT, 4, torch.zeros(NUM_JOINTS), stairs=stairs
  )
  assert isinstance(rep, Go2TerrainRepresentation)
  rep.configure(torch.tensor([[-3.0, 3.0]] * NUM_JOINTS), _sim_context())
  rep.configure_terrain(go2[1], heightmap if scan else None)
  return rep


# ---------------------------------------------------------------------------
# Terrain and height map
# ---------------------------------------------------------------------------


class TestTerrain:
  def test_columns_and_step_heights(self, terrain):
    entity, _ = terrain
    gen = stairs_terrain_cfg(SMALL_STAIRS)
    names = list(gen.sub_terrains)
    up, down = names.index(STAIRS_UP), names.index(STAIRS_DOWN)
    origins = entity.terrain_origins
    # The pit's floor is below the ground, the pyramid's top above it, and both
    # move away from the ground as the step height rises along the rows.
    assert (origins[:, up, 2] < 0).all() and (origins[:, down, 2] > 0).all()
    assert (np.diff(origins[:, down, 2]) > 0).all()
    assert (np.diff(origins[:, up, 2]) < 0).all()

  def test_heightmap_matches_ray_casts(self, terrain, heightmap):
    """At cell centres the map is exact: compare with MuJoCo's own rays."""
    _, model = terrain
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rng = np.random.default_rng(0)
    nx, ny = heightmap.shape
    cells = np.stack([rng.integers(0, nx, 2000), rng.integers(0, ny, 2000)], -1)
    xy = heightmap.lower.numpy() + (cells + 0.5) * heightmap.resolution
    geom = np.zeros(1, dtype=np.int32)
    expected = []
    for x, y in xy:
      dist = mujoco.mj_ray(
        model,
        data,
        np.array([x, y, 10.0]),
        np.array([0.0, 0.0, -1.0]),
        None,
        1,
        -1,
        geom,
      )
      expected.append(10.0 - dist)
    got = heightmap.height(torch.tensor(xy, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(got, np.array(expected), atol=1e-4)

  def test_height_is_bilinear_between_cells(self):
    hm = TerrainHeightMap(np.array([[0.0, 0.0], [1.0, 1.0]]), (0.0, 0.0), 1.0)
    # Centres at x = 0.5 (height 0) and 1.5 (height 1); halfway is 0.5.
    assert hm.height(torch.tensor([1.0, 0.5])).item() == pytest.approx(0.5)
    assert hm.height(torch.tensor([-5.0, 0.5])).item() == pytest.approx(
      0.0
    )  # held edge
    xy = torch.tensor([1.2, 0.5], requires_grad=True)
    hm.height(xy).backward()
    assert xy.grad[0].item() == pytest.approx(1.0)  # differentiable across a cell

  def test_static_non_box_geoms_are_refused(self):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    with pytest.raises(ValueError, match="static boxes"):
      TerrainHeightMap.from_model(spec.compile(), 0.1)


class TestHeightScan:
  def _step_map(self) -> TerrainHeightMap:
    """Ground at 0 for x < 0.5 and 0.2 beyond, 1 cm cells."""
    xs = np.arange(-200, 200) * 0.01 + 0.005
    heights = np.where(xs[:, None] > 0.5, 0.2, 0.0) * np.ones((1, 400))
    return TerrainHeightMap(heights, (-2.0, -2.0), 0.01)

  def test_grid_size(self):
    assert num_scan_points((1.6, 1.0), 0.1) == 187
    assert scan_offsets((1.6, 1.0), 0.1).shape == (187, 2)

  def test_scan_turns_with_heading_only(self):
    hm = self._step_map()
    offsets = torch.tensor([[0.8, 0.0], [-0.8, 0.0]])
    pos = torch.tensor([0.0, 0.0, 0.3])
    facing = torch.tensor([1.0, 0.0, 0.0, 0.0])
    back = torch.tensor([0.0, 0.0, 0.0, 1.0])  # 180 deg about z
    assert height_scan(hm, pos, facing, offsets).tolist() == pytest.approx([0.1, 0.3])
    assert height_scan(hm, pos, back, offsets).tolist() == pytest.approx([0.3, 0.1])
    # A pitched base scans the same level grid.
    half = math.radians(15) / 2
    pitched = torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0])
    assert height_scan(hm, pos, pitched, offsets).tolist() == pytest.approx([0.1, 0.3])


# ---------------------------------------------------------------------------
# Foot kinematics and the height above the feet
# ---------------------------------------------------------------------------


class TestFootKinematics:
  def test_matches_mujoco_sites(self, go2):
    model, feet = go2
    data = mujoco.MjData(model)
    gen = torch.Generator().manual_seed(0)
    quats = _random_quat(16, gen)
    joints = 0.5 * torch.randn(16, NUM_JOINTS, generator=gen)
    site_ids = [model.site(n).id for n in FOOT_SITE_NAMES]
    expected = []
    for quat, q in zip(quats, joints, strict=True):
      data.qpos[:3] = [0.3, -0.2, 0.7]
      data.qpos[3:7] = quat.numpy()
      data.qpos[7:] = q.numpy()
      mujoco.mj_kinematics(model, data)
      expected.append(data.site_xpos[site_ids, 2] - data.xpos[1, 2])
    got = feet.relative_z(quats, joints)
    np.testing.assert_allclose(got.numpy(), np.array(expected), atol=1e-5)

  def test_height_above_feet_on_flat_ground(self, go2):
    """Standing with a sole on the ground, it is the base height above the ground."""
    model, feet = go2
    q = torch.tensor([0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2)
    rel = feet.relative_z(torch.tensor([1.0, 0.0, 0.0, 0.0]), q)
    base_z = FOOT_RADIUS - rel.min()  # put the lowest sole on z = 0
    assert vt.height_above_feet(rel, FOOT_RADIUS).item() == pytest.approx(base_z.item())
    assert 0.25 < base_z.item() < 0.35


# ---------------------------------------------------------------------------
# Terrain representation
# ---------------------------------------------------------------------------


class TestTerrainRepresentation:
  def test_z_is_height_above_feet_not_world_height(self, go2, heightmap):
    rep = _terrain_rep(go2, heightmap, scan=False)
    assert rep.rep_state_dim == 10 + 2 * NUM_JOINTS and rep.num_scan == 0
    high, low = _standing_state(4, root_z=5.0), _standing_state(4, root_z=0.3)
    z_high, z_low = rep.represent(high)[:, 0], rep.represent(low)[:, 0]
    torch.testing.assert_close(z_high, z_low)
    assert 0.25 < z_high[0].item() < 0.35

  def test_prediction_keeps_z_kinematic(self, go2, heightmap):
    rep = _terrain_rep(go2, heightmap, scan=False)
    state = _standing_state(4)
    rep_state = rep.represent(state)
    aux = rep.extract_aux_state(state)
    prediction = 0.3 * torch.randn(4, rep.prediction_dim)
    next_aux, next_rep = rep.apply_prediction(aux, rep_state, prediction, DT)
    qj = rep.joint_state(next_rep)[:, :NUM_JOINTS]
    torch.testing.assert_close(
      next_rep[:, 0], rep.height_above_feet(next_aux[:, 3:7], qj)
    )
    # The full state keeps the integrated world position, not the rep z.
    full = rep.reconstruct_full_state(next_aux, next_rep)
    torch.testing.assert_close(full[:, :3], next_aux[:, :3])

  def test_scan_channels_follow_the_gencoord_channels(self, go2, heightmap, terrain):
    rep = _terrain_rep(go2, heightmap, scan=True)
    assert rep.num_scan == 187 and rep.rep_state_dim == 10 + 2 * NUM_JOINTS + 187
    entity, _ = terrain
    state = _standing_state(4, root_z=0.0)
    state[:, :3] = torch.as_tensor(entity.terrain_origins[2, 1], dtype=torch.float32)
    state[:, 2] += 0.3
    rep_state = rep.represent(state)
    expected = height_scan(heightmap, state[:, :3], state[:, 3:7], rep._scan_points)
    torch.testing.assert_close(rep.scan(rep_state), expected)
    torch.testing.assert_close(
      rep.base(rep_state), _terrain_rep(go2, heightmap, False).represent(state)
    )
    # Spawned in the pit, the scan's centre reads the standing height and its rim
    # reads the walls of the pit around it.
    assert rep.scan(rep_state)[:, 93].mean().item() == pytest.approx(0.3, abs=0.01)


class TestImaginedStairs:
  def _env(self, rep) -> Go2VelocityWorldModelEnv:
    ctx = _sim_context()
    dynamics = Dynamics(
      rep,
      NUM_JOINTS,
      ctx.output_dim,
      torch.full((NUM_JOINTS,), 0.29),
      torch.zeros(NUM_JOINTS),
      hidden_dims=(64,),
    )
    dynamics.eval()
    return Go2VelocityWorldModelEnv(dynamics, rep, Go2StairsTaskCfg(), DT, 1, 0.05)

  def _batch(self, state: torch.Tensor) -> TensorDict:
    n = len(state)
    return TensorDict(
      {
        "state": state,
        "prev_action": torch.zeros(n, NUM_JOINTS),
        "sim_ctx": torch.zeros(n, _sim_context().output_dim),
        "command": torch.tensor([[0.5, 0.0, 0.0]]).repeat(n, 1),
      },
      batch_size=[n],
    )

  @pytest.mark.parametrize("scan", [False, True])
  def test_rollout_with_and_without_scan(self, go2, heightmap, scan):
    rep = _terrain_rep(go2, heightmap, scan)
    env = self._env(rep)
    obs = env.reset(self._batch(_standing_state(5, root_z=0.3)))
    assert obs["goal_velocity"].shape == (5, 3 + rep.num_scan)
    assert obs["critic"].shape[-1] == rep.rep_state_dim + 3 + _sim_context().output_dim
    for _ in range(3):
      obs, reward, term = env.step(torch.zeros(5, NUM_JOINTS))
    assert torch.isfinite(reward).all() and torch.isfinite(term).all()
    assert obs["goal_velocity"].shape == (5, 3 + rep.num_scan)

  def test_standing_on_a_high_step_does_not_count_as_a_fall(self, go2, heightmap):
    """With the world height, a robot below its env origin (walking down a
    pyramid) would read as fallen; the height above the feet does not."""
    rep = _terrain_rep(go2, heightmap, scan=False)
    env = self._env(rep)
    env.reset(self._batch(_standing_state(3, root_z=-1.5)))
    _, term = env._reward_and_termination(torch.zeros(3, NUM_JOINTS))
    assert (term < 0.01).all()


# ---------------------------------------------------------------------------
# Env configs
# ---------------------------------------------------------------------------


class TestEnvCfg:
  def test_stairs_env(self):
    task = Go2StairsTaskCfg()
    cfg = go2_velocity_env_cfg(task)
    terrain = cfg.scene.terrain
    assert terrain.terrain_type == "generator"
    assert list(terrain.terrain_generator.sub_terrains) == [
      "flat",
      STAIRS_UP,
      STAIRS_DOWN,
    ]
    assert terrain.max_init_terrain_level == task.stairs.max_init_level
    assert cfg.observations["full_state"].terms["root_pos"].func is root_pos_w
    assert "terrain_scan" in cfg.observations["critic"].terms
    assert cfg.terminations["fall"].func is go2_mdp.fall_above_feet
    assert cfg.terminations["out_of_terrain_bounds"].time_out
    assert cfg.curriculum["terrain_levels"].params["command_name"] == COMMAND_NAME
    # The reward and commands are the flat task's.
    flat = go2_velocity_env_cfg()
    assert list(cfg.rewards) == list(flat.rewards)
    assert cfg.commands[COMMAND_NAME].ranges == flat.commands[COMMAND_NAME].ranges

  def test_flat_env_is_unchanged(self):
    cfg = go2_velocity_env_cfg()
    assert cfg.scene.terrain.terrain_type == "plane"
    assert cfg.terminations["fall"].func is go2_mdp.fall
    assert cfg.curriculum == {}

  def test_ppo_actor_matches_the_supermimic_actor(self):
    cfg = go2_ppo_env_cfg(Go2StairsTaskCfg())
    assert set(cfg.observations) == {"actor", "critic"}
    actor = cfg.observations["actor"]
    assert actor.enable_corruption
    proprio = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions"]
    assert list(actor.terms) == [*proprio, "command"]
    for name in proprio:
      assert actor.terms[name].history_length == PPO_HISTORY_LENGTH
    assert actor.terms["joint_pos"].params == {"biased": True}
    assert actor.terms["projected_gravity"].noise.n_max == pytest.approx(0.05)
    assert actor.terms["actions"].noise is None
    assert "terrain_scan" in cfg.observations["critic"].terms


class TestEvalStairs:
  def test_saved_task_cfgs_round_trip(self):
    import json
    from dataclasses import asdict

    from supermimic.go2.config import Go2VelocityTaskCfg
    from supermimic.scripts.eval_go2_stairs import _task_from_json

    scan_task = Go2StairsTaskCfg(stairs=Go2StairsCfg(height_scan=True))
    assert _task_from_json(json.loads(json.dumps(asdict(scan_task)))) == scan_task
    flat = _task_from_json(json.loads(json.dumps(asdict(Go2VelocityTaskCfg()))))
    assert (
      flat.stairs == Go2StairsCfg()
    )  # a flat run is evaluated on the default stairs
    assert flat.command == Go2VelocityTaskCfg().command

  def test_summary_counts_the_highest_step_cleared_in_a_row(self):
    from supermimic.scripts.eval_go2_stairs import TERRAINS, EvalStairsCfg, summarize

    stairs = Go2StairsCfg(num_rows=3)
    rows = np.repeat(np.arange(3), 3 * 2)  # 2 robots per tile
    cols = np.tile(np.repeat(np.arange(3), 2), 3)
    up = cols == TERRAINS.index(STAIRS_UP)
    # Up stairs: rows 0 and 2 cleared, row 1 not -> only row 0 counts.
    success = ~up | (rows != 1)
    res = {
      "success": success,
      "fell": ~success,
      "out_of_bounds": np.zeros(len(rows), bool),
      "progress": np.where(success, 4.5, 1.0),
      "time_to_goal": np.where(success, 8.0, np.nan),
      "climb": np.zeros(len(rows)),
    }
    summary = summarize(
      rows, cols, res, stairs, "test", EvalStairsCfg(goal_distance=4.2)
    )
    assert summary["overall"][STAIRS_UP]["max_step_80pct"] == pytest.approx(0.04)
    assert summary["overall"][STAIRS_UP]["success"] == pytest.approx(2 / 3)
    assert summary["overall"][STAIRS_DOWN]["max_step_80pct"] == pytest.approx(0.20)
