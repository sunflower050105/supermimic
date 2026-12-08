"""Step-response test of the Go2 velocity policy (paper Appendix G.2), in CPU MuJoCo.

Protocol, as Appendix G.2: from standing, the policy holds one fixed command for
5 s; each command gets four trials. The relative steady-state error is the norm
of the mean velocity error over the last 2 s divided by the norm of the command,
with the planar velocity in the heading frame and the yaw rate in the world frame.
The per-command value is the median over the trials that did not fall. Commands
form a 15 x 15 grid on each of the planes vx-vy, vx-wz and vy-wz (third component
zero) over the training command range, with the standing command left out.

Go2 adaptations: the grid spans the Go2 command ranges (``Go2CommandCfg``), and the
robot first stands for 1 s at a zero command. The trials differ through the
training randomization: foot friction, joint calibration offsets and base CoM
offset (``Go2DomainRandCfg``), plus the training sensor noise.

  python3 src/supermimic/scripts/eval_go2_step_response.py           # newest run
  python3 src/supermimic/scripts/eval_go2_step_response.py --grid 5 --trials 1   # quick look

Writes ``results.csv``, ``summary.json`` and ``step_response.png`` to
``<run dir>/eval_step_response/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play_go2_mujoco as play  # noqa: E402

SETTLE_S = 1.0
STEP_S = 5.0
WINDOW_S = 2.0
ERROR_CAP = 0.9

# Training randomization (Go2DomainRandCfg).
FOOT_FRICTION = (0.3, 1.2)
ENCODER_BIAS = (-0.01, 0.01)
BASE_COM = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))

PLANES = (("vx", "vy"), ("vx", "wz"), ("vy", "wz"))
AXES = {"vx": 0, "vy": 1, "wz": 2}

# A few readable commands for the absolute-error table.
CANONICAL = (
  ("forward 0.5", (0.5, 0.0, 0.0)),
  ("forward 1.0", (1.0, 0.0, 0.0)),
  ("forward 1.5", (1.5, 0.0, 0.0)),
  ("backward 1.0", (-1.0, 0.0, 0.0)),
  ("left 0.5", (0.0, 0.5, 0.0)),
  ("right 0.5", (0.0, -0.5, 0.0)),
  ("turn left 1.0", (0.0, 0.0, 1.0)),
  ("turn right 1.0", (0.0, 0.0, -1.0)),
  ("forward 1.0 + turn 1.0", (1.0, 0.0, 1.0)),
)

_worker: dict = {}


def _init_worker(policy_path: str, noise: bool) -> None:
  import mujoco
  import onnxruntime as ort

  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  session = ort.InferenceSession(policy_path, options, providers=["CPUExecutionProvider"])
  meta = session.get_modelmeta().custom_metadata_map
  model = play.build_model(meta["joint_names"].split(","))
  foot_ids = [model.geom(f"{leg}_foot_collision").id for leg in ("FL", "FR", "RL", "RR")]
  base_id = model.body("base_link").id
  _worker.update(
    mujoco=mujoco, model=model, data=mujoco.MjData(model), session=session, meta=meta,
    noise=noise, foot_ids=foot_ids, base_id=base_id,
    friction0=model.geom_friction[foot_ids, 0].copy(), ipos0=model.body_ipos[base_id].copy(),
  )


def _trial(job: tuple[str, tuple[float, float, float], int]) -> dict:
  """One step response: randomize, stand, hold the command, measure the last 2 s."""
  plane, command, seed = job
  w = _worker
  mujoco, model, data = w["mujoco"], w["model"], w["data"]
  rng = np.random.default_rng(seed)

  model.geom_friction[w["foot_ids"], 0] = rng.uniform(*FOOT_FRICTION)  # shared by all feet
  model.body_ipos[w["base_id"]] = w["ipos0"] + [rng.uniform(*r) for r in BASE_COM]
  policy = play.Go2Policy(model, w["session"], w["meta"], noise=w["noise"], rng=rng)
  policy.encoder_bias = rng.uniform(*ENCODER_BIAS, size=len(policy.joint_names))
  data.time = 0.0
  policy.reset(data)

  command = np.asarray(command, dtype=float)
  zero = np.zeros(3)
  settle = round(SETTLE_S / play.CONTROL_DT)
  steps = round(STEP_S / play.CONTROL_DT)
  window = round(WINDOW_S / play.CONTROL_DT)
  velocities = []
  fell = False
  for k in range(settle + steps):
    policy.act(data, zero if k < settle else command)
    for _ in range(play.DECIMATION):
      mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    if policy.fallen(data):
      fell = True
      break
    if k >= settle + steps - window:
      velocities.append(play.measured_velocity(data))

  model.geom_friction[w["foot_ids"], 0] = w["friction0"]
  model.body_ipos[w["base_id"]] = w["ipos0"]
  result = {"plane": plane, "vx": command[0], "vy": command[1], "wz": command[2],
            "seed": seed, "fell": fell}
  if fell:
    result.update(err_vx=np.nan, err_vy=np.nan, err_wz=np.nan, rel_err=np.nan)
  else:
    error = np.mean(velocities, axis=0) - command
    result.update(
      err_vx=error[0], err_vy=error[1], err_wz=error[2],
      rel_err=float(np.linalg.norm(error) / np.linalg.norm(command)),
    )
  return result


def grid_commands(n: int) -> list[tuple[str, tuple[float, float, float]]]:
  values = {axis: np.linspace(lo, hi, n) for axis, (lo, hi) in zip(AXES, play.CMD_RANGES)}
  commands = []
  for a, b in PLANES:
    for va in values[a]:
      for vb in values[b]:
        c = np.zeros(3)
        c[AXES[a]], c[AXES[b]] = va, vb
        if np.linalg.norm(c) > 1e-9:  # standing is left out
          commands.append((f"{a}-{b}", tuple(float(x) for x in c)))
  return commands


def per_command(rows: list[dict]) -> dict[tuple, dict]:
  """Per step response ``(plane, vx, vy, wz)``: median relative error over non-fallen
  trials and the fall count. Commands on a shared axis count once per plane, as the
  paper's 672 step responses do."""
  grouped: dict[tuple, list[dict]] = {}
  for r in rows:
    grouped.setdefault((r["plane"], r["vx"], r["vy"], r["wz"]), []).append(r)
  out = {}
  for key, trials in grouped.items():
    ok = [t["rel_err"] for t in trials if not t["fell"]]
    out[key] = {
      "median_rel_err": float(np.median(ok)) if ok else np.nan,
      "falls": sum(t["fell"] for t in trials),
      "trials": len(trials),
    }
  return out


def plot(rows: list[dict], n: int, path: Path, title: str) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  stats = per_command(rows)
  values = {axis: np.linspace(lo, hi, n) for axis, (lo, hi) in zip(AXES, play.CMD_RANGES)}
  units = {"vx": "vx [m/s]", "vy": "vy [m/s]", "wz": "wz [rad/s]"}
  fig, panels = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
  image = None
  for ax, (a, b) in zip(panels, PLANES):
    grid = np.full((n, n), np.nan)
    all_fell = []
    for i, vb in enumerate(values[b]):
      for j, va in enumerate(values[a]):
        c = np.zeros(3)
        c[AXES[a]], c[AXES[b]] = va, vb
        s = stats.get((f"{a}-{b}", *(float(x) for x in c)))
        if s is None:
          continue
        if s["falls"] == s["trials"]:
          grid[i, j] = ERROR_CAP
          all_fell.append((va, vb))
        else:
          grid[i, j] = min(s["median_rel_err"], ERROR_CAP)
    da = (values[a][1] - values[a][0]) / 2
    db = (values[b][1] - values[b][0]) / 2
    image = ax.imshow(
      grid, origin="lower", cmap="viridis_r", vmin=0.0, vmax=ERROR_CAP, aspect="auto",
      extent=(values[a][0] - da, values[a][-1] + da, values[b][0] - db, values[b][-1] + db),
    )
    if all_fell:
      ax.scatter(*zip(*all_fell), marker="x", color="red", s=40, label="fell in every trial")
      ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel(units[a])
    ax.set_ylabel(units[b])
    third = next(x for x in AXES if x not in (a, b))
    ax.set_title(f"{a}-{b} plane ({third} = 0)")
  fig.colorbar(image, ax=panels, label=f"relative steady-state error (capped at {ERROR_CAP})")
  fig.suptitle(title)
  fig.savefig(path, dpi=130)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--policy", help="policy_velocity.onnx (default: newest under logs/go2_velocity)")
  parser.add_argument("--grid", type=int, default=15, help="grid points per axis (paper: 15)")
  parser.add_argument("--trials", type=int, default=4, help="trials per command (paper: 4)")
  parser.add_argument("--no-noise", action="store_true", help="turn off the training sensor noise")
  parser.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
  parser.add_argument("--out", help="output directory (default: <run dir>/eval_step_response)")
  args = parser.parse_args()

  policy_path = Path(args.policy) if args.policy else play.newest_policy()
  out_dir = Path(args.out) if args.out else policy_path.parent / "eval_step_response"
  out_dir.mkdir(parents=True, exist_ok=True)

  grid = grid_commands(args.grid)
  jobs = []
  for plane, command in grid:
    jobs += [(plane, command, len(jobs) + t) for t in range(args.trials)]  # one seed per trial
  canonical_jobs = [("canonical", c, 10_000_000 + 10 * i + t)
                    for i, (_, c) in enumerate(CANONICAL) for t in range(args.trials)]
  print(f"[INFO] {len(grid)} step responses x {args.trials} trials + {len(CANONICAL)} canonical "
        f"commands, {args.workers} workers, sensor noise {'off' if args.no_noise else 'on'}")

  start = time.perf_counter()
  with Pool(args.workers, initializer=_init_worker,
            initargs=(str(policy_path), not args.no_noise)) as pool:
    rows = pool.map(_trial, jobs, chunksize=8)
    canonical_rows = pool.map(_trial, canonical_jobs)
  print(f"[INFO] {len(rows) + len(canonical_rows)} trials in {time.perf_counter() - start:.0f} s")

  with open(out_dir / "results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["plane", "vx", "vy", "wz", "seed", "fell",
                                           "err_vx", "err_vy", "err_wz", "rel_err"])
    writer.writeheader()
    writer.writerows(rows)

  stats = per_command(rows)
  medians = np.array([s["median_rel_err"] for s in stats.values()])
  all_fell = [k for k, s in stats.items() if s["falls"] == s["trials"]]
  capped = np.where(np.isnan(medians), ERROR_CAP, np.minimum(medians, ERROR_CAP))
  falls = sum(r["fell"] for r in rows)
  per_plane = {}
  for plane in sorted({k[0] for k in stats}):
    m = [s["median_rel_err"] for k, s in stats.items() if k[0] == plane]
    per_plane[plane] = float(np.nanmedian(m))
  canonical = {}
  for name, command in CANONICAL:
    trials = [r for r in canonical_rows if (r["vx"], r["vy"], r["wz"]) == command]
    ok = [r for r in trials if not r["fell"]]
    canonical[name] = {
      "command": command,
      "falls": len(trials) - len(ok),
      "abs_err": [float(np.median([abs(r[k]) for r in ok])) if ok else None
                  for k in ("err_vx", "err_vy", "err_wz")],
      "rel_err": float(np.median([r["rel_err"] for r in ok])) if ok else None,
    }
  summary = {
    "policy": str(policy_path),
    "step_responses": len(stats),
    "trials": len(rows),
    "falls": int(falls),
    "step_responses_with_any_fall": int(sum(s["falls"] > 0 for s in stats.values())),
    "step_responses_all_trials_fell": [list(k) for k in all_fell],
    "median_rel_err": float(np.median(capped)),
    "rel_err_percentiles_10_25_75_90": [float(np.percentile(capped, q)) for q in (10, 25, 75, 90)],
    "share_below_0.1": float(np.mean(capped < 0.1)),
    "share_below_0.2": float(np.mean(capped < 0.2)),
    "median_rel_err_per_plane": per_plane,
    "canonical": canonical,
    "paper_reference": "SuperMimic G1 RL encoder: median 0.16 over 672 commands, no falls",
  }
  (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  plot(rows, args.grid, out_dir / "step_response.png",
       f"Go2 step responses: median relative error {summary['median_rel_err']:.3f} over "
       f"{len(stats)} step responses, {falls} falls in {len(rows)} trials")

  print(f"[RESULT] median relative error {summary['median_rel_err']:.3f} "
        f"(paper, G1: 0.16); per plane {json.dumps({k: round(v, 3) for k, v in per_plane.items()})}")
  print(f"[RESULT] share of step responses below 0.1: {summary['share_below_0.1']:.0%}, "
        f"below 0.2: {summary['share_below_0.2']:.0%}; falls {falls}/{len(rows)}, "
        f"step responses where every trial fell: {len(all_fell)}")
  print("[RESULT] canonical commands (median absolute steady-state error):")
  for name, c in canonical.items():
    e = c["abs_err"]
    err = "all trials fell" if e[0] is None else f"vx {e[0]:.3f}  vy {e[1]:.3f}  wz {e[2]:.3f}  rel {c['rel_err']:.3f}"
    print(f"  {name:24s} falls {c['falls']}  {err}")
  print(f"[OUTPUT] {out_dir}")


if __name__ == "__main__":
  main()
