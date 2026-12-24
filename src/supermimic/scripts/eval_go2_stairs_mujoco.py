"""The stairs evaluation in plain MuJoCo on the CPU: the sim-to-sim twin of
``eval_go2_stairs.py``, for when no GPU is at hand.

The protocol is ``eval_go2_stairs.py``'s:
- Every tile of the training stairs (10 step heights x flat/up/down) gets
  ``--episodes`` robots.
- Each starts on the tile's centre platform facing +x: x/y within +-0.2 m,
  yaw within +-0.15 rad, 0.01-0.05 m above the default height.
- Each is commanded straight ahead at 0.6 m/s for 20 s.
- A robot succeeds when it gets 4.2 m along x from its start (past the last
  step) before it falls.

Up tiles are pits to climb out of; down tiles are pyramids to walk down. The
sensor noise is training's; the robot is nominal (no domain randomization).
The simulator is MuJoCo C, not MuJoCo Warp.

It needs only numpy, mujoco and onnxruntime, plus ``matplotlib`` for the plot.
Policies are ONNX files. The terrain is a ``terrain.npz`` from
``export_go2_stairs.py``.

  python3 src/supermimic/scripts/eval_go2_stairs_mujoco.py \\
      --terrain logs/go2_stairs/<scan run>/terrain.npz \\
      --policy PPO=logs/rsl_rl/go2_stairs_ppo/<time>/<time>_go2-stairs-ppo.onnx \\
               blind=logs/go2_stairs/<blind run>/policy_velocity.onnx \\
               scan=logs/go2_stairs/<scan run>/policy_velocity.onnx

Writes ``results.csv`` (one row per robot), ``summary.json`` and ``stairs.png``
to ``--out`` (default ``logs/go2_stairs/eval_stairs_mujoco/``).
"""

from __future__ import annotations

import argparse
import csv
import json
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
  REPO_ROOT,
  Go2Policy,
  Terrain,
  build_model,
)

SPEED = 0.6
EPISODE_S = 20.0
POSE_XY, POSE_YAW, POSE_DZ = 0.2, 0.15, (0.01, 0.05)
MEAN_DZ = 0.03  # play_go2_mujoco's BASE_START_HEIGHT already includes it
TERRAINS = ("flat", "stairs_up", "stairs_down")


def run_tile(job: tuple) -> list[dict]:
  """All episodes of one policy on one tile (one worker process)."""
  label, policy_path, terrain_path, name, row, episodes, goal, seed = job
  terrain = Terrain(Path(terrain_path))
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1  # one core per worker
  session = ort.InferenceSession(
    policy_path, options, providers=["CPUExecutionProvider"]
  )
  meta = session.get_modelmeta().custom_metadata_map
  model = build_model(meta["joint_names"].split(","), terrain)
  data = mujoco.MjData(model)
  rng = np.random.default_rng([seed, row, TERRAINS.index(name)])
  policy = Go2Policy(model, session, meta, noise=True, rng=rng, terrain=terrain)
  origin, _ = terrain.tile(name, row)
  col = terrain.names.index(name)
  command = np.array([SPEED, 0.0, 0.0])
  rows = []
  for ep in range(episodes):
    offset = [
      rng.uniform(-POSE_XY, POSE_XY),
      rng.uniform(-POSE_XY, POSE_XY),
      rng.uniform(*POSE_DZ) - MEAN_DZ,
    ]
    policy.origin = origin + offset
    policy.reset(data, yaw=rng.uniform(-POSE_YAW, POSE_YAW))
    start = data.qpos[:3].copy()
    progress, outcome, t_goal, climb = 0.0, "timeout", float("nan"), 0.0
    for k in range(int(EPISODE_S / CONTROL_DT)):
      policy.act(data, command)
      for _ in range(DECIMATION):
        mujoco.mj_step(model, data)
      mujoco.mj_forward(model, data)
      progress = max(progress, data.qpos[0] - start[0])
      if progress >= goal:
        outcome, t_goal, climb = (
          "success",
          (k + 1) * CONTROL_DT,
          data.qpos[2] - start[2],
        )
        break
      if policy.fallen(data):
        outcome = "fell"
        break
    rows.append(
      {
        "policy": label,
        "terrain": name,
        "row": row,
        "step_height": round(float(terrain.step_height[row, col]), 4),
        "tread": round(float(terrain.tread[row, col]), 3),
        "episode": ep,
        "outcome": outcome,
        "progress": round(progress, 3),
        "time_to_goal": t_goal,
        "climb": round(float(climb), 3),
      }
    )
  return rows


def summarize(results: list[dict], labels: list[str], num_rows: int) -> dict:
  summary = {}
  for label in labels:
    per_tile, overall = [], {}
    for name in TERRAINS:
      tiles = []
      for row in range(num_rows):
        r = [
          x
          for x in results
          if x["policy"] == label and x["terrain"] == name and x["row"] == row
        ]
        if not r:
          continue
        times = [x["time_to_goal"] for x in r if x["outcome"] == "success"]
        tiles.append(
          {
            "terrain": name,
            "row": row,
            "step_height": r[0]["step_height"],
            "tread": r[0]["tread"],
            "robots": len(r),
            "success": float(np.mean([x["outcome"] == "success" for x in r])),
            "fell": float(np.mean([x["outcome"] == "fell" for x in r])),
            "mean_progress": float(np.mean([x["progress"] for x in r])),
            "median_time_to_goal": float(np.median(times)) if times else None,
          }
        )
      per_tile += tiles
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
    summary[label] = {"overall": overall, "per_tile": per_tile}
  return summary


def plot(summary: dict, out: Path) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
  fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
  titles = ("Up stairs (climb out of a pit)", "Down stairs (walk off a pyramid)")
  for ax, name, title in zip(axes, TERRAINS[1:], titles, strict=True):
    for i, (label, s) in enumerate(summary.items()):
      tiles = [p for p in s["per_tile"] if p["terrain"] == name]
      x = [100 * p["step_height"] for p in tiles]
      y = [100 * p["success"] for p in tiles]
      ax.plot(
        x, y, "-o", color=colors[i % 3], lw=2, ms=6, mec="white", mew=1.5, label=label
      )
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("step height (cm)")
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
  axes[0].set_ylabel("success (%)")
  axes[0].set_ylim(-3, 103)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    frameon=False,
    loc="upper left",
    ncol=len(labels),
    bbox_to_anchor=(0.005, 0.93),
  )
  fig.suptitle(
    "Stairs success in plain MuJoCo (CPU, sim-to-sim); 0.6 m/s, 4.2 m goal, "
    f"{summary_robots(summary)} robots per tile. Lines at 100% overlap.",
    fontsize=10,
    color="#666666",
    x=0.01,
    ha="left",
  )
  fig.tight_layout(rect=(0, 0, 1, 0.88))
  fig.savefig(out, dpi=130, facecolor="white")


def summary_robots(summary: dict) -> int:
  first = next(iter(summary.values()))["per_tile"]
  return first[0]["robots"] if first else 0


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--policy", nargs="+", required=True, metavar="LABEL=ONNX")
  parser.add_argument(
    "--terrain", required=True, help="terrain.npz (export_go2_stairs.py)"
  )
  parser.add_argument("--episodes", type=int, default=16, help="robots per tile")
  parser.add_argument("--goal-distance", type=float, default=4.2)
  parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--out", default=str(REPO_ROOT / "logs/go2_stairs/eval_stairs_mujoco")
  )
  args = parser.parse_args()

  policies = dict(p.split("=", 1) for p in args.policy)
  terrain = Terrain(Path(args.terrain))
  num_rows = len(terrain.origins)
  jobs = [
    (label, path, args.terrain, name, row, args.episodes, args.goal_distance, args.seed)
    for label, path in policies.items()
    for name in TERRAINS
    for row in range(num_rows)
  ]
  print(
    f"[INFO] {len(policies)} policies x {len(jobs) // len(policies)} tiles x "
    f"{args.episodes} robots on {args.workers} processes"
  )
  results: list[dict] = []
  with ProcessPoolExecutor(args.workers) as pool:
    for i, rows in enumerate(pool.map(run_tile, jobs), 1):
      results += rows
      if i % 10 == 0 or i == len(jobs):
        print(f"[INFO] {i}/{len(jobs)} tiles done", flush=True)

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  with open(out / "results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, list(results[0]))
    writer.writeheader()
    writer.writerows(results)
  summary = summarize(results, list(policies), num_rows)
  meta = {
    "policies": policies,
    "terrain": args.terrain,
    "episodes": args.episodes,
    "speed": SPEED,
    "episode_s": EPISODE_S,
    "goal_distance": args.goal_distance,
    "simulator": f"MuJoCo {mujoco.__version__} (C, CPU)",
    "noise": "training",
    "domain_randomization": "none (nominal robot)",
  }
  (out / "summary.json").write_text(json.dumps({"config": meta, **summary}, indent=2))
  plot(summary, out / "stairs.png")
  for label, s in summary.items():
    print(f"== {label}")
    for name, o in s["overall"].items():
      best = (
        f"{o['max_step_80pct']:.3f} m" if o["max_step_80pct"] is not None else "none"
      )
      print(
        f"  {name:11s} success {o['success']:.0%}  fell {o['fell']:.0%}  "
        f"max step at >=80% (all lower rows too) {best}"
      )
    for p in s["per_tile"]:
      if p["terrain"] != "flat":
        print(
          f"  {p['terrain']:11s} step {p['step_height']:.3f} tread {p['tread']:.2f}  "
          f"success {p['success']:4.0%}  fell {p['fell']:4.0%}  "
          f"progress {p['mean_progress']:.2f} m"
        )
  print(f"[INFO] Wrote {out}/results.csv, summary.json, stairs.png")


if __name__ == "__main__":
  main()
