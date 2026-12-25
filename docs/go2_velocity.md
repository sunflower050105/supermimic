# SuperMimic on the Unitree Go2: velocity tracking on flat ground

This port trains a blind Go2 velocity tracker with SuperMimic's loop
(arXiv 2610.28480): collect in mjlab, fit a differentiable world model on 8-step
windows, then improve the policy by backpropagating 32 imagined steps with a
critic. It is kept apart from JEPLO on purpose. The G1 code is untouched; every
Go2 file lives in `src/supermimic/go2/`.

## 1. Setup (once per machine)

```bash
cd ~/Jeplo/supermimic
git switch -c dev                     # the new files are untracked; they move with you
git clone https://github.com/HybridRobotics/mjlab_research.git ../mjlab_research
uv sync                               # Python 3.13 venv with torch, mjlab_research, etc.
wandb login                           # or: export WANDB_MODE=offline
```

On AutoDL, keep the same sibling layout (`supermimic/` next to `mjlab_research/`),
because `pyproject.toml` points at `../mjlab_research`.

## 2. Check before training

```bash
uv run pytest tests/test_go2_velocity_terms.py tests/test_go2_wm_env.py tests/test_go2_env_cfg.py -q
uv run pytest -q                      # the released suite too: confirms mjlab_research matches

# Smoke run on the RTX 5090: a few minutes, exercises the CUDA-graph capture
WANDB_MODE=offline uv run src/supermimic/scripts/train_go2_velocity.py \
  --num_envs 256 --runner.max_iterations 300 --runner.save_interval 100 --runner.run_name smoke
```

The smoke run passes when it reaches iteration 300 without an exception (the
policy update is captured as a CUDA graph on its 4th call), `Loss/state` falls
and `logs/go2_velocity/<time>/` holds `world_model.pt`, `actor.pt`, `critic.pt`
and `policy_velocity.onnx`.

## 3. Full run

```bash
uv run src/supermimic/scripts/train_go2_velocity.py --runner.run_name go2_v0
```

Defaults: 4096 envs, 100k iterations, all paper hyperparameters. Every field of
`Go2VelocityTaskCfg` and `Go2VelocityRunnerCfg` is a flag, for example
`--task.command.lin_vel_x -1.0 2.0` or `--runner.action_noise_std 0`.
If tyro rejects an underscore flag, use dashes (`--runner.run-name`).

What to watch in W&B:

| Key | Meaning |
|---|---|
| `Train/mean_episode_length` | rises to 1000 (20 s) when the robot stops falling |
| `Episode_Reward/track_lin_vel`, `track_yaw_rate` | tracking quality in the simulator |
| `Loss/state`, `Loss/root_pos`, `Loss/joint_vel`, ... | world-model 8-step error (Fig. 3c) |
| `Policy/reward`, `Policy/value_function`, `Policy/grad_norm` | imagined return and critic fit |
| `Perf/wall_clock_h` | wall-clock hours, for the training-cost curve |

## 4. Paper vs. released code

Where the two disagree, the port follows the paper only where the released code
has nothing for the velocity task; otherwise it keeps the code's behaviour and
lists the difference here.

| Item | Paper | Released code | Go2 port |
|---|---|---|---|
| Actor input | last 10 proprio frames (App. A) | default `actor_obs="rep_state"` (privileged state), `history_length=1` | proprio, 10 frames |
| Velocity interface | RL encoder on the Table A.6 reward (§4.5) | only the distillation baseline: command read from the reference motion, motion-tracking reward | RL velocity task, Table A.6 reward |
| Velocity encoder | MLP (256, 256) on command + history feature (Table A.4) | decoder widths, command only | (256, 256), command only |
| Reward, termination, obs heads | "learned or analytic" (§3.2) | all analytic; the network learns only the dynamics | analytic, shared with the simulator |
| Collection action noise | N(0, 0.1²) (Table A.5) | none | 0.1 (`--runner.action_noise_std`) |
| Learning-rate schedule | cosine to 0.03× over 250k iterations | none, constant 2e-4 | constant, as code |
| Optimizer | Adam (Table A.5) | Muon on hidden Linear weights, fused Adam elsewhere | as code |
| World-model precision | TF32 (Fig. 5 caption) | bf16 autocast in `Dynamics` | as code |
| Gencoord imagined joint-pos sensor | sim context includes calibration offsets | omits the encoder bias the sim sensor carries (maxcoord adds it) | adds it |
| Training length | 320k (motion), 100k (velocity, App. G) | `max_iterations=1_000_000` | 100k |
| k, H, γ, λ, buffer, UTD, critic epochs, clipping | 8, 32, 0.99, 0.95, 1000, 0.4, 5×4, 1.0 / 0.1 | same | same |

Also worth knowing: `scripts/benchmark.py` in the release measures simulator vs.
world-model speed (Fig. 5a); there is no released script for the failed-motion
count of Appendix F.

## 5. What is Go2-specific

| Item | Value | Source |
|---|---|---|
| Robot model | `go2/xmls/go2.xml` + meshes | unitree_rl_mjlab (Apache-2.0), from MuJoCo Menagerie |
| PD gains, effort limits, armature | 20 / 1, 23.5 Nm, 0.01 (hip, thigh); 40 / 2, 45 Nm, 0.02 (calf) | unitree_rl_mjlab Go2 |
| Action scale | α = 0.25 · τ_max / K_p = 0.294 (hip, thigh), 0.281 (calf) | paper / BeyondMimic rule |
| Default pose | thigh 0.9, calf −1.8, hips 0.1 rad outward | mjlab angles, Unitree hip sign |
| Fall height | 0.15 m (Go2 stands at about 0.28 m) | G1 uses 0.35 m |
| Command ranges | v_x ∈ [−1, 1.5], v_y ∈ [−0.8, 0.8], ω_z ∈ [−1.5, 1.5] | G1: [−1.5, 2], ±1.32, ±3.35 |
| CoM randomization | Table A.3 ranges applied to `base_link` | the paper's torso |

Everything else is the paper's: observation terms and noise (Table A.1), friction
0.3–1.2 and ±0.01 rad calibration offsets (Table A.3), no pushes, the Table A.6
reward and fall rule, command resampling every 5 s with 10% standing (App. G),
network sizes (Table A.4) and hyperparameters (Table A.5).

## 6. Verifying the released G1 code (optional)

Figure 4(a) is the cheapest claim to check: on LAFAN1 (40 clips), SuperMimic
reaches a training return of 0.82 in 1.2 h on one H100. Run it with the paper's
deployable actor:

```bash
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion_file <comma-separated LAFAN1 G1 .npz files> \
  --runner.actor_obs proprio --runner.history_length 10 --runner.run_name g1_lafan_verify
```

The default `--registry_name` points at the authors' W&B registry. Without
access, convert the LAFAN1 G1 retargets with mjlab's `csv_to_npz` (the BeyondMimic
procedure) and pass them with `--motion_file`.

## 7. Stairs: the blind test, its upper bound and PPO

The blind world model has never seen terrain. On stairs the next state depends
on ground it cannot observe, so it should fail there: the motivation for
LI-JEPLO, whose JEPA latent is meant to carry that ground.

**Terrain** (`go2/terrain.py`, `Go2StairsCfg`). JEPLO's stair terrain rebuilt
from mjlab boxes: 9 m tiles; flat (20% of robots), up stairs (a pit to climb
out of, 40%) and down stairs (a pyramid to walk down, 40%); step height
0.04 to 0.20 m over 10 curriculum rows; tread drawn per tile in 0.25 to 0.35 m;
2 m centre platform. mjlab's `terrain_levels_vel` promotes a robot after it
walks half a tile, i.e. off the staircase. Reward, commands and randomization
are the flat task's.

**What changes in the world model** (`Go2TerrainRepresentation`).
- `z` is the base height above the lowest sole (from forward kinematics), not
  above the env origin, which on stairs says nothing about the ground
  underfoot. The fall rule uses it in both the simulator (`fall_above_feet`,
  foot sites) and imagination. On flat ground it equals the old height.
- The full state stores the world-frame root position.
- Upper bound (`--task.stairs.height-scan True`): 187 heights of the base above the
  known terrain (1.6 x 1.0 m, yaw-aligned) are appended to the WM state, read
  from a rasterized height map at the imagined pose. The dynamics and the
  critic get them as state, the actor with its command. Training exports no
  ONNX for it; `export_go2_stairs.py` writes one (see below).

**Runs** (about 3 h each when all three share the RTX 5090):

```bash
# Blind SuperMimic
uv run src/supermimic/scripts/train_go2_stairs.py --runner.run_name go2-stairs-blind
# Privileged upper bound
uv run src/supermimic/scripts/train_go2_stairs.py --task.stairs.height-scan True \
  --runner.run_name go2-stairs-scan
# Blind PPO (privileged critic with the scan), mjlab's trainer
uv run src/supermimic/scripts/train_go2_ppo.py Supermimic-Go2-Velocity-Stairs-PPO \
  --env.scene.num-envs 4096 --agent.run-name go2-stairs-ppo
```

Logs go to `logs/go2_stairs/` (SuperMimic) and `logs/rsl_rl/go2_stairs_ppo/`
(PPO). `Curriculum/terrain_levels/*` in W&B shows the mean row per terrain.

**Evaluation** (`scripts/eval_go2_stairs.py`, in mjlab on the GPU). Robots on
every tile walk straight ahead at 0.6 m/s from the centre platform; success is
getting past the last step before falling. It reports success and fall rates
per step height, up and down, and the highest step cleared by at least 80% of
robots (on that row and every lower one):

```bash
uv run src/supermimic/scripts/eval_go2_stairs.py --run logs/go2_stairs/<time>
uv run src/supermimic/scripts/eval_go2_stairs.py --run logs/go2_velocity/<time>  # flat go2_v0
uv run src/supermimic/scripts/eval_go2_stairs.py --ppo-run logs/rsl_rl/go2_stairs_ppo/<time>
```

**In plain MuJoCo** (CPU, no GPU or mjlab needed to watch or evaluate):

- `export_go2_stairs.py` writes the training terrain into a run folder as
  `terrain.npz`: the same boxes, the height map the scan reads, and the tile
  origins. For the scan run it also writes `policy_velocity.onnx` (input:
  history, command, 187 scan heights).
- `play_go2_mujoco.py` then runs any of the three policies on that terrain:
  `--tile up 5` starts on a tile, `t down 3` in the terminal moves there. For
  the scan policy it computes the scan as training does (orange dots). The PPO
  ONNX from mjlab works as is.
- `eval_go2_stairs_mujoco.py` repeats `eval_go2_stairs.py`'s protocol on the
  CPU, with training's sensor noise but no domain randomization.
  On the flat go2_v0 run it matches the GPU evaluation:

  | | Up | Down | Highest step at ≥80% |
  |---|---|---|---|
  | CPU | 1% success, 7% falls | 43% success | 0.076 m |
  | GPU | 1% success, 13% falls | 42% success | 0.076 m |

```bash
python src/supermimic/scripts/export_go2_stairs.py --run logs/go2_stairs/<time>
python3 src/supermimic/scripts/play_go2_mujoco.py \
  --policy logs/go2_stairs/<time>/policy_velocity.onnx --tile up 5 --cmd 0.6 0 0
python3 src/supermimic/scripts/eval_go2_stairs_mujoco.py \
  --terrain logs/go2_stairs/<time>/terrain.npz \
  --policy PPO=logs/rsl_rl/go2_stairs_ppo/<time>/<time>_go2-stairs-ppo.onnx \
           blind=logs/go2_stairs/<blind>/policy_velocity.onnx \
           scan=logs/go2_stairs/<scan>/policy_velocity.onnx
```

**JEPLO's stair benchmark.** `eval_go2_jeplo_stairs.py` rebuilds JEPLO's MuJoCo
stair test (`JEPLO-main/deployment/evaluation/velocity_benchmark`, terrain
`benchmark_stairs`):
- Course: ten 0.20 m rises with 0.30 m runs, 1.6 m wide, and a 1.2 m landing
  at 2 m, starting 3 m ahead of the robot.
- Trial: the robot stands for 2 s, then walks with JEPLO's IMU yaw hold.
- Scoring: JEPLO's `stair_landing_v1` rule. A fall, or leaving the 0.8 m
  corridor, ends the trial.
- Friction: the feet's 0.4 by default, or 1.0 on the stairs with
  `--stair-friction 1.0`.

`tests/test_go2_jeplo_stairs.py` checks the course against JEPLO's scene file
and the yaw hold against JEPLO's unit test. It also covers the scorer's edge
cases.

Differences that remain:
- Robot: training's model, whose feet have no rolling or twisting friction.
- Perception: blind or training's height scan, where JEPLO uses LiDAR depth.
- Trials vary only through the training sensor noise.

mjlab's PPO policy turns about 3°/s while standing, so it fails JEPLO's 5° start
check. `--warmup-yaw-hold` (not part of JEPLO's protocol) also holds the course
heading during the warm-up.

Results, successes out of 100 at each speed, with `--warmup-yaw-hold` so that all
three policies share one protocol. Scan figures in brackets use JEPLO's exact
protocol; there, PPO is invalid in 89% of trials. The JEPLO row is JEPLO's own
`my_policy_r2` (depth student) in its own MuJoCo runs: three repeats in the 1.0
condition, one in the 0.4 one.

| Stair friction, deadline | Speeds (m/s) | PPO (blind) | SuperMimic blind | SuperMimic + scan | JEPLO `my_policy_r2` |
|---|---|---|---|---|---|
| 0.4, 16 s (runner default) | 0.8 / 1.0 | 3 / 26 | 0 / 0 | 12 / 81 (15 / 93) | not run |
| 1.0, 30 s | 0.8 / 1.0 | 65 / 73 | 0 / 0 | 75 / 93 (77 / 98) | 78 / 71, 79 / 52, 73 / 62 |
| 0.4, 30 s | 0.5 / 0.7 | 1 / 11 | 0 / 0 | 7 / 34 (6 / 33) | 40 / 18 |

- Blind SuperMimic never climbs the first 0.20 m riser. On the training stairs
  it already stalls from about 0.09 m.
- The scan policy stalls about seven steps up when it drifts toward the
  course's side edge. Its 1 m-wide scan then sees the 2 m side drop, which
  training stairs never have. On stairs widened to 10 m, the same trial
  reaches the landing. It does better at higher speeds because it reaches the
  top before drifting far.
- At JEPLO's 0.4 friction, both PPO and the scan policy are far below their
  results at friction 1.0. Training's nominal foot friction is 0.6, randomized
  over 0.3–1.2.
- The warm-up hold costs the scan policy up to 12 points (81 vs 93). Compare
  policies only within one protocol.

**JEPLO's recent protocol, repeated as JEPLO did.** Both SuperMimic policies
pass JEPLO's start check, so these runs use its exact protocol: stair friction
1.0, 30 s, 0.8 / 1.0 m/s, 100 trials per speed, seeds 0, 100 and 200
(`logs/go2_stairs/jeplo_benchmark/supermimic_standard_friction1_30s/`).
Each cell gives successes out of 100 at 0.8 / 1.0 m/s.

| Policy | Seed 0 | Seed 100 | Seed 200 | With stair centering (seed 0) |
|---|---|---|---|---|
| SuperMimic blind | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| SuperMimic + scan | 77 / 98 | 71 / 98 | 74 / 98 | 100 / 100 |
| JEPLO `my_policy_r2` (its own runs, seeds 0 / 100 / 200) | 78 / 71 | 79 / 52 | 73 / 62 | not run |

The scan policy's failures are drift, not climbing. With `--stair-centering`
(JEPLO's privileged diagnostic, which removes sideways drift) it succeeds in
all 200 trials. Without centering, the trials at 0.8 m/s reach a median
largest yaw of 12–14° and a median largest sideways offset of 0.52–0.58 m.
Despite the yaw hold, the robot either walks off the side (7–9 trials per
seed) or stalls near the edge, where its scan sees the drop (14–18). At
1.0 m/s it reaches the top sooner: median 4–5° and 0.27 m. Blind SuperMimic
never climbs the first riser, even with centering.
`supermimic_vs_jeplo.png` in that folder plots the table. The comparison with
JEPLO is not like for like: the scan reads exact heights, while JEPLO's
policy uses LiDAR depth.

```bash
python3 src/supermimic/scripts/play_go2_mujoco.py \
  --policy logs/go2_stairs/<scan>/policy_velocity.onnx --terrain jeplo --cmd 0.8 0 0
python3 src/supermimic/scripts/eval_go2_jeplo_stairs.py --warmup-yaw-hold \
  --stair-friction 1.0 --duration 30 \
  --policy PPO=logs/rsl_rl/go2_stairs_ppo/<time>/<time>_go2-stairs-ppo.onnx \
           blind=logs/go2_stairs/<blind>/policy_velocity.onnx \
           scan=logs/go2_stairs/<scan>/policy_velocity.onnx
```

## 8. Files

| File | Role |
|---|---|
| `go2/config.py` | task config shared by env and world model |
| `go2/velocity_terms.py` | pure-torch reward and fall rule (simulator and imagination) |
| `go2/mdp.py` | mjlab reward and termination terms calling the above |
| `go2/robot.py`, `go2/xmls/` | Go2 entity |
| `go2/env_cfg.py` | mjlab env |
| `go2/representation.py` | gencoord state without motion FK, encoder bias in the imagined sensor |
| `go2/wm_env.py` | imagined env |
| `go2/runner.py` | training loop |
| `scripts/train_go2_velocity.py` | entry point |
| `go2/terrain.py` | stairs generator, terrain height map, height scan |
| `scripts/train_go2_stairs.py`, `scripts/train_go2_ppo.py` | stairs and PPO entry points |
| `scripts/eval_go2_stairs.py` | success and falls per step height |
| `scripts/export_go2_stairs.py` | training terrain and scan-policy ONNX for plain MuJoCo |
| `scripts/play_go2_mujoco.py` | MuJoCo viewer (flat or stairs, keyboard commands) |
| `scripts/eval_go2_stairs_mujoco.py` | the stairs evaluation in MuJoCo on the CPU |
| `scripts/eval_go2_jeplo_stairs.py` | JEPLO's ten-step stair benchmark (course, yaw hold, `stair_landing_v1`) in MuJoCo |
| `models.py` | `MultiEncoderAE(encoder_hidden_dims=...)`; default keeps released behaviour |
