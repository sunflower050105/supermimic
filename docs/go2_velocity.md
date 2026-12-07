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

## 7. Files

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
| `models.py` | `MultiEncoderAE(encoder_hidden_dims=...)`; default keeps released behaviour |
