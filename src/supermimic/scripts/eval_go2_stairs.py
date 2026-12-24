"""Evaluate a Go2 velocity policy on the training stairs, per step height.

Every tile of the stairs grid (10 step heights x {flat, up, down}) gets
``--envs-per-tile`` robots. Each starts on the tile's centre platform facing
+x (yaw within +-0.15 rad) and is commanded straight ahead at ``--speed``
for one episode. Down tiles are pyramids (walk down from the top), up tiles
are pits (climb out). A robot succeeds when it gets ``--goal-distance``
along x from its start before it falls or runs out of time; by default
that is past the last step, at the tile's edge. Randomization and sensor
noise are the training ones.

  # SuperMimic (a stairs run, or the flat go2_v0 run, which has never seen stairs)
  uv run src/supermimic/scripts/eval_go2_stairs.py --run logs/go2_stairs/<time>
  # PPO baseline
  uv run src/supermimic/scripts/eval_go2_stairs.py \\
      --ppo-run logs/rsl_rl/go2_stairs_ppo/<time>

Writes ``results.csv`` (one row per robot), ``summary.json`` and
``stairs.png`` to ``<run>/eval_stairs/``.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import mjlab
import mjlab.tasks  # noqa: F401  (registers mjlab tasks before supermimic.tasks loads)
import numpy as np
import torch
import tyro

from supermimic.go2 import config as go2_config
from supermimic.go2.config import Go2StairsCfg, Go2StairsTaskCfg
from supermimic.go2.env_cfg import COMMAND_NAME, go2_ppo_env_cfg, go2_velocity_env_cfg
from supermimic.go2.runner import Go2VelocityRunner, Go2VelocityRunnerCfg
from supermimic.go2.terrain import FLAT, STAIRS_DOWN, STAIRS_UP
from supermimic.scripts.train_utils import create_env, setup_device

TERRAINS = (FLAT, STAIRS_UP, STAIRS_DOWN)
"""Column order of ``go2.terrain.stairs_terrain_cfg``."""
_ARCH_FIELDS = (
  "history_length",
  "latent_dim",
  "actor_hidden_dims",
  "encoder_hidden_dims",
  "critic_hidden_dims",
  "dynamics_hidden_dims",
  "termination_softness",
)


@dataclass
class EvalStairsCfg:
  run: str | None = None
  """SuperMimic run folder (``actor.pt`` and ``go2_cfg.json``)."""
  ppo_run: str | None = None
  """PPO run folder (rsl_rl ``model_*.pt``)."""
  checkpoint: str | None = None
  """PPO checkpoint file name; default the highest-numbered one."""
  speed: float = 0.6
  """Forward command [m/s]."""
  episode_s: float = 20.0
  envs_per_tile: int = 32
  goal_distance: float | None = None
  """Distance along x that counts as across [m]; default half a tile minus 0.3 m."""
  noise: bool = True
  """Training sensor noise on the actor's input."""
  out: str | None = None
  device: str | None = None


# ---------------------------------------------------------------------------
# Configs from a run folder
# ---------------------------------------------------------------------------


def _tuplify(value):
  if isinstance(value, list):
    return tuple(_tuplify(v) for v in value)
  return value


def _task_from_json(data: dict) -> Go2StairsTaskCfg:
  """``Go2StairsTaskCfg`` from a run's saved ``task_cfg``; a flat run has no
  ``stairs`` entry and gets the default stairs."""

  def part(cls, key):
    return (
      cls(**{k: _tuplify(v) for k, v in data[key].items()}) if key in data else cls()
    )

  return Go2StairsTaskCfg(
    reward=part(go2_config.Go2RewardCfg, "reward"),
    termination=part(go2_config.Go2TerminationCfg, "termination"),
    command=part(go2_config.Go2CommandCfg, "command"),
    domain_rand=part(go2_config.Go2DomainRandCfg, "domain_rand"),
    episode_length_s=data.get("episode_length_s", 20.0),
    stairs=part(Go2StairsCfg, "stairs"),
  )


def _supermimic_cfgs(run: Path) -> tuple[Go2StairsTaskCfg, Go2VelocityRunnerCfg]:
  """The run's task on stairs (a flat run keeps its task and gets default
  stairs) and its actor architecture."""
  saved = json.loads((run / "go2_cfg.json").read_text())
  task = _task_from_json(saved["task_cfg"])
  arch = {k: _tuplify(saved["runner_cfg"][k]) for k in _ARCH_FIELDS}
  runner = Go2VelocityRunnerCfg(**arch, buffer_size=64, export_onnx=False)
  return task, runner


def _eval_env_cfg(cfg_fn: Callable, task: Go2StairsTaskCfg, args: EvalStairsCfg):
  env_cfg = cfg_fn(task)
  env_cfg.curriculum = {}  # levels stay where they are put
  env_cfg.episode_length_s = args.episode_s
  command = env_cfg.commands[COMMAND_NAME]
  command.resampling_time_range = (1e9, 1e9)
  command.rel_standing_envs = 0.0
  command.ranges.lin_vel_x = (args.speed, args.speed)
  command.ranges.lin_vel_y = (0.0, 0.0)
  command.ranges.ang_vel_z = (0.0, 0.0)
  env_cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2),
    "y": (-0.2, 0.2),
    "z": (0.01, 0.05),
    "yaw": (-0.15, 0.15),
  }
  return env_cfg


# ---------------------------------------------------------------------------
# Policies: obs -> actions, plus a hook after each step
# ---------------------------------------------------------------------------


class SuperMimicPolicy:
  def __init__(self, env, run: Path, task, runner_cfg, noise: bool, device: str):
    self.runner = Go2VelocityRunner(env, runner_cfg, task, device=device)
    actor = self.runner.policy_learner.actor
    actor.load_state_dict(torch.load(run / "actor.pt", map_location=device))
    actor.eval()
    if not noise:
      self.runner._representation._proprio_noise_bounds.zero_()

  def start(self) -> None:
    self.runner.seed_sim_history()

  def __call__(self, obs):
    return self.runner.policy_learner.actor(self.runner.actor_input(obs))

  def after_step(self, obs, dones) -> None:
    self.runner.advance_sim_history(obs["actor"].to(self.runner.device), dones)


class PpoPolicy:
  def __init__(self, env, checkpoint: Path, device: str):
    from mjlab.rl import MjlabOnPolicyRunner

    from supermimic.scripts.train_go2_ppo import go2_ppo_runner_cfg

    runner = MjlabOnPolicyRunner(
      env, asdict(go2_ppo_runner_cfg("eval", 1)), device=device
    )
    runner.load(
      str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
    self.policy = runner.get_inference_policy(device=device)

  def start(self) -> None:
    pass

  def __call__(self, obs):
    return self.policy(obs)

  def after_step(self, obs, dones) -> None:
    pass


def _newest_checkpoint(run: Path) -> Path:
  ckpts = sorted(
    run.glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1])
  )
  if not ckpts:
    raise FileNotFoundError(f"no model_*.pt in {run}")
  return ckpts[-1]


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def _place_on_tiles(env, envs_per_tile: int) -> tuple[np.ndarray, np.ndarray]:
  """Put ``envs_per_tile`` robots on every tile; return each env's (row, col)."""
  terrain = env.unwrapped.scene.terrain
  num_rows, num_cols = terrain.terrain_origins.shape[:2]
  tiles = np.arange(env.num_envs) // envs_per_tile
  rows, cols = tiles // num_cols, tiles % num_cols
  device = terrain.terrain_levels.device
  terrain.terrain_levels[:] = torch.as_tensor(rows, device=device)
  terrain.terrain_types[:] = torch.as_tensor(cols, device=device)
  terrain.env_origins[:] = terrain.terrain_origins[
    terrain.terrain_levels, terrain.terrain_types
  ]
  return rows, cols


def rollout(env, policy, steps: int, goal: float, device: str) -> dict[str, np.ndarray]:
  unwrapped = env.unwrapped
  robot = unwrapped.scene["robot"]
  terms = unwrapped.termination_manager
  obs, _ = env.reset()
  policy.start()
  start = robot.data.root_link_pos_w.clone()
  n = env.num_envs
  done = torch.zeros(n, dtype=torch.bool, device=device)
  fell = torch.zeros_like(done)
  out_of_bounds = torch.zeros_like(done)
  success_time = torch.full((n,), float("nan"), device=device)
  progress = torch.zeros(n, device=device)
  climb = torch.zeros(n, device=device)
  with torch.inference_mode():
    for k in range(steps):
      actions = policy(obs)
      obs, _, dones, _ = env.step(actions)
      dones = dones.to(device).bool()
      new = dones & ~done
      fell |= new & terms.get_term("fall").bool()
      if "out_of_terrain_bounds" in terms.active_terms:
        out_of_bounds |= new & terms.get_term("out_of_terrain_bounds").bool()
      alive = ~done & ~dones  # still in its first episode after this step
      pos = robot.data.root_link_pos_w
      progress = torch.where(
        alive, torch.maximum(progress, pos[:, 0] - start[:, 0]), progress
      )
      reached = alive & (progress >= goal) & torch.isnan(success_time)
      success_time = torch.where(reached, (k + 1) * unwrapped.step_dt, success_time)
      climb = torch.where(reached, pos[:, 2] - start[:, 2], climb)
      done |= dones
      policy.after_step(obs, dones)
  success = ~torch.isnan(success_time)
  return {
    "success": success.cpu().numpy(),
    "fell": (fell & ~success).cpu().numpy(),
    "out_of_bounds": (out_of_bounds & ~success).cpu().numpy(),
    "progress": progress.cpu().numpy(),
    "time_to_goal": success_time.cpu().numpy(),
    "climb": climb.cpu().numpy(),
  }


# ---------------------------------------------------------------------------
# Summary and plot
# ---------------------------------------------------------------------------


def summarize(rows, cols, res, stairs: Go2StairsCfg, label: str, args) -> dict:
  lo, hi = stairs.step_height
  per_tile = []
  for r in range(stairs.num_rows):
    height = lo + (hi - lo) * r / max(stairs.num_rows - 1, 1)
    for c, name in enumerate(TERRAINS):
      m = (rows == r) & (cols == c)
      if not m.any():
        continue
      t = res["time_to_goal"][m & res["success"]]
      per_tile.append(
        {
          "terrain": name,
          "row": int(r),
          "step_height": round(height, 4),
          "robots": int(m.sum()),
          "success": float(res["success"][m].mean()),
          "fell": float(res["fell"][m].mean()),
          "mean_progress": float(res["progress"][m].mean()),
          "median_time_to_goal": float(np.median(t)) if t.size else None,
        }
      )
  overall = {}
  for name in TERRAINS:
    tiles = [p for p in per_tile if p["terrain"] == name]
    overall[name] = {
      "success": float(np.mean([p["success"] for p in tiles])),
      "fell": float(np.mean([p["fell"] for p in tiles])),
      # The highest step every lower row also clears at least 80% of the time.
      "max_step_80pct": max(
        (
          p["step_height"]
          for i, p in enumerate(tiles)
          if all(q["success"] >= 0.8 for q in tiles[: i + 1])
        ),
        default=None,
      ),
    }
  return {
    "policy": label,
    "speed": args.speed,
    "episode_s": args.episode_s,
    "goal_distance": args.goal_distance,
    "noise": args.noise,
    "overall": overall,
    "per_tile": per_tile,
  }


def plot(summary: dict, path: Path) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
  for ax, name, title in (
    (axes[0], STAIRS_UP, "Up (climb out of a pit)"),
    (axes[1], STAIRS_DOWN, "Down (from a pyramid top)"),
  ):
    tiles = [p for p in summary["per_tile"] if p["terrain"] == name]
    h = [p["step_height"] for p in tiles]
    ax.plot(h, [p["success"] for p in tiles], "o-", label="success")
    ax.plot(h, [p["fell"] for p in tiles], "x--", label="fell")
    ax.set_title(title)
    ax.set_xlabel("step height [m]")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
  axes[0].set_ylabel("share of robots")
  axes[0].legend()
  flat = summary["overall"][FLAT]["success"]
  fig.suptitle(
    f"{summary['policy']}: {summary['speed']} m/s forward "
    f"(flat tiles: {flat:.0%} success)"
  )
  fig.tight_layout()
  fig.savefig(path, dpi=120)


def main() -> None:
  args = tyro.cli(EvalStairsCfg, config=mjlab.TYRO_FLAGS)
  if (args.run is None) == (args.ppo_run is None):
    raise SystemExit("give exactly one of --run (SuperMimic) or --ppo-run (PPO)")
  device = setup_device(args.device)

  if args.run is not None:
    run = Path(args.run)
    task, runner_cfg = _supermimic_cfgs(run)
    cfg_fn = go2_velocity_env_cfg
    label = f"SuperMimic {run.name}"
  else:
    run = Path(args.ppo_run)
    task, runner_cfg = Go2StairsTaskCfg(), None
    cfg_fn = go2_ppo_env_cfg
    checkpoint = run / args.checkpoint if args.checkpoint else _newest_checkpoint(run)
    label = f"PPO {run.name}/{checkpoint.name}"
  stairs = task.stairs
  if args.goal_distance is None:
    args.goal_distance = stairs.tile_size / 2 - 0.3

  num_envs = stairs.num_rows * len(TERRAINS) * args.envs_per_tile
  env = create_env(_eval_env_cfg(cfg_fn, task, args), num_envs, device)
  rows, cols = _place_on_tiles(env, args.envs_per_tile)
  if runner_cfg is not None:
    policy = SuperMimicPolicy(env, run, task, runner_cfg, args.noise, device)
  else:
    policy = PpoPolicy(env, checkpoint, device)
  rows, cols = _place_on_tiles(env, args.envs_per_tile)  # the runner reset the env
  print(
    f"[INFO] {label}: {num_envs} robots, {args.envs_per_tile} per tile, "
    f"{args.speed} m/s for up to {args.episode_s} s, goal {args.goal_distance:.1f} m"
  )

  steps = round(args.episode_s / env.unwrapped.step_dt)
  res = rollout(env, policy, steps, args.goal_distance, device)
  summary = summarize(rows, cols, res, stairs, label, args)

  out = Path(args.out) if args.out else run / "eval_stairs"
  out.mkdir(parents=True, exist_ok=True)
  with open(out / "results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["terrain", "row", *res])
    for i in range(num_envs):
      writer.writerow([TERRAINS[cols[i]], rows[i], *(res[k][i] for k in res)])
  (out / "summary.json").write_text(json.dumps(summary, indent=2))
  plot(summary, out / "stairs.png")

  for name, o in summary["overall"].items():
    print(
      f"[RESULT] {name:12s} success {o['success']:.0%}  fell {o['fell']:.0%}  "
      f"highest step cleared by >=80% (all lower rows too): {o['max_step_80pct']}"
    )
  for p in summary["per_tile"]:
    if p["terrain"] != FLAT:
      print(
        f"  {p['terrain']:12s} step {p['step_height']:.3f} m  success "
        f"{p['success']:.0%}  fell {p['fell']:.0%}  progress {p['mean_progress']:.1f} m"
      )
  print(f"[OUTPUT] {out}")
  env.close()


if __name__ == "__main__":
  main()
