"""SuperMimic training loop for the Go2 velocity task.

``SuperMimicRunner`` with the motion-specific parts removed: no motion command,
no return-based reset sampler (there is no motion timeline to bin), one
velocity encoder instead of the motion + velocity encoders. The three phases
are unchanged (Figure 2, Algorithm A.1):

1. collect: the policy acts in mjlab with action noise (Table A.5); the
   executed action goes to the replay buffer;
2. fit the world model on k = 8 step windows (``WorldModelLearner``);
3. improve the policy by BPTT over H = 32 imagined steps with a critic
   (``ActorCriticPolicyLearner``) in ``Go2VelocityWorldModelEnv``.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import wandb
from tensordict import TensorDict

from supermimic.envs.world_model_env import sample_start
from supermimic.go2.config import Go2VelocityTaskCfg
from supermimic.go2.representation import make_go2_representation
from supermimic.go2.wm_env import Go2VelocityWorldModelEnv, actor_goal
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.exporter import _export_velocity
from supermimic.runners.supermimic_runner import ActorCriticCfg, BpttCfg, Ratio
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from supermimic.utils.helpers import extract_action_scale_offset
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import log_model_artifact

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

TASK_NAME = "velocity"


@dataclass
class Go2VelocityRunnerCfg:
  """Defaults follow Tables A.4 and A.5 and Appendix G of the paper."""

  wandb_project: str = "supermimic-go2"
  run_name: str | None = None
  experiment: str = "go2_velocity"
  """Log folder under ``logs/`` and the default W&B run-name prefix."""
  buffer_size: int = 1000
  """Replay steps per env (Table A.5)."""
  history_length: int = 10
  """Proprio frames the actor sees (Appendix A). The released G1 default is 1."""
  log_interval: int = 10
  save_interval: int = 1000
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 100_000
  """Env steps of the whole batch; Appendix G trains the velocity runs 100k."""
  replay_ratio: int = 16
  """With 4096 envs, 10 x 2048 windows of 8 steps: update-to-data 0.4 (Table A.5)."""
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  """Shared decoder (Table A.4)."""
  encoder_hidden_dims: tuple[int, ...] = (256, 256)
  """Velocity encoder (Table A.4). The released code reuses the decoder widths."""
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  action_noise_std: float = 0.1
  """Collection noise N(0, 0.1^2) per action dim (Table A.5); 0 disables. The
  released G1 runner collects without it."""
  command_relabel_prob: float = 0.0
  """Share of imagined rollouts given a fresh command instead of the logged one."""
  export_onnx: bool = True
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticPolicyLearnerCfg)


def _no_motion_goal(*args, **kwargs):
  raise RuntimeError("Go2 velocity goals come from the env command, not a motion clip")


class Go2VelocityRunner:
  """Trains the world model and the velocity policy on the Go2 env."""

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: Go2VelocityRunnerCfg,
    task: Go2VelocityTaskCfg,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task = task
    self.device = device
    unwrapped = env.unwrapped

    obs, _ = env.reset()
    full_state_dim = obs["full_state"].shape[-1]
    self._num_goals = obs["goal"].shape[-1]
    if self._num_goals != 3:
      raise RuntimeError(f"expected a 3-d velocity command, got {self._num_goals}")
    self._num_actions = env.num_actions

    self._sim_context = SimContext.from_env(unwrapped)
    default_joint_pos = unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
    self._representation = make_go2_representation(
      full_state_dim,
      self._num_actions,
      unwrapped.step_dt,
      unwrapped.cfg.decimation,
      default_joint_pos,
      stairs=getattr(task, "stairs", None),
    ).to(device)
    self._representation.bind(unwrapped, self._sim_context)

    action_scale, action_offset = extract_action_scale_offset(env)
    self._dynamics = Dynamics(
      self._representation,
      self._num_actions,
      self._sim_context.output_dim,
      action_scale,
      action_offset,
      hidden_dims=cfg.dynamics_hidden_dims,
    ).to(device)

    rep = self._representation
    print(
      f"[INFO] Full state {full_state_dim}, rep state {rep.rep_state_dim}, "
      f"prediction {rep.prediction_dim}, actions {self._num_actions}"
    )
    print(
      f"[INFO] Sim context {self._sim_context.output_dim} dims "
      f"{[s.name for s in self._sim_context.specs]}"
    )
    print(f"[INFO] Action scale {action_scale.tolist()}")
    if rep.num_scan:
      print(
        f"[INFO] Privileged height scan: {rep.num_scan} points in the WM state, "
        "the critic and the actor goal"
      )

    self.action_manager = unwrapped.action_manager
    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=cfg.buffer_size,
      num_envs=env.num_envs,
      device=device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, self._representation, cfg.wm, device=device
    )
    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

    self._init_policy()
    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  # ------------------------------------------------------------------
  # Setup
  # ------------------------------------------------------------------

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    rep, num_actions = self._representation, self._num_actions
    schema = {
      "state": FieldSpec(rep.full_state_dim),
      "action": FieldSpec(num_actions),
      "prev_action": FieldSpec(num_actions),
      "command": FieldSpec(self._num_goals),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
      "sim_ctx": FieldSpec(self._sim_context.output_dim),
    }
    if self.cfg.history_length > 1:
      # Real sensor, read only by the imagined history warm-start (sample_start).
      schema["actor_obs"] = FieldSpec(rep.proprio_obs_dim(num_actions))
    return schema

  def _init_policy(self) -> None:
    cfg, rep = self.cfg, self._representation
    spec = TaskSpec(
      name=TASK_NAME,
      goal_dim=self._num_goals + rep.num_scan,
      extract_training_goal=_no_motion_goal,
    )
    actor = MultiEncoderAE(
      obs_dim=rep.proprio_obs_dim(self._num_actions),
      action_dim=self._num_actions,
      task_specs=[spec],
      slot_mix={TASK_NAME: 1.0},
      latent_dim=cfg.latent_dim,
      hidden_dims=cfg.actor_hidden_dims,
      latent_bc_weight=0.0,
      history_length=cfg.history_length,
      encoder_hidden_dims=cfg.encoder_hidden_dims,
    ).to(self.device)
    critic = build_mlp(
      rep.rep_state_dim + self._num_goals + self._sim_context.output_dim,
      cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    self.wm_env = Go2VelocityWorldModelEnv(
      dynamics=self._dynamics,
      representation=rep,
      task=self.task,
      step_dt=self.env.unwrapped.step_dt,
      history_length=cfg.history_length,
      termination_softness=cfg.termination_softness,
      command_relabel_prob=cfg.command_relabel_prob,
      device=self.device,
    )
    if torch.device(self.device).type == "cuda":
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    if isinstance(cfg.policy, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, cfg.policy, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, cfg.policy, device=self.device
      )

  # ------------------------------------------------------------------
  # Real-sim observation history (as SuperMimicRunner)
  # ------------------------------------------------------------------

  def seed_sim_history(self) -> None:
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  # ------------------------------------------------------------------
  # Collection
  # ------------------------------------------------------------------

  def actor_input(self, obs: TensorDict) -> TensorDict:
    """The actor's input from the simulator obs, as deployed: the noisy sensor
    history and the goal (the command, plus the scan in the upper bound).
    ``eval_go2_stairs.py`` acts through this too."""
    rep = self._representation
    sensor = rep.add_proprio_noise(obs["actor"].to(self.device))
    goal = obs["goal"].to(self.device)
    if rep.num_scan:
      goal = actor_goal(rep, goal, rep.represent(obs["full_state"].to(self.device)))
    return build_actor_obs_td({TASK_NAME: goal}, self._collection_history(sensor))

  def step(self) -> int:
    """One env step of every env: act, step mjlab, log the transition."""
    num_envs = self.env.num_envs
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      command = obs["goal"].to(self.device)
      sim_ctx = self._sim_context.read(self.env.unwrapped)

      actor_td = self.actor_input(obs)
      actions = self.policy_learner.actor(actor_td)
      if self.cfg.action_noise_std > 0.0:
        actions = actions + self.cfg.action_noise_std * torch.randn_like(actions)
      prev_action = self.action_manager.action.clone()

      next_obs, rewards, dones, extras = self.env.step(actions)

      truncated = extras.get(
        "time_outs", torch.zeros(num_envs, dtype=torch.bool, device=self.device)
      ).to(self.device, torch.bool)
      terminated = dones.to(self.device).bool() & ~truncated

      fields: dict[str, torch.Tensor] = {
        "state": curr_states,
        "action": actions,
        "prev_action": prev_action,
        "command": command,
        "terminated": terminated,
        "truncated": truncated,
        "sim_ctx": sim_ctx,
      }
      if self.cfg.history_length > 1:
        fields["actor_obs"] = sim_actor_obs
      self.replay_buffer.insert(TensorDict(fields, batch_size=[num_envs]))
      self._pending_norm_updates.append(
        (curr_states.clone(), actions.clone(), actor_td.detach().clone())
      )

      self.advance_sim_history(next_obs["actor"].to(self.device), dones)
      self.logger.process_env_step(
        rewards, self.env.unwrapped.termination_manager.terminated, extras
      )

    self._flush_normalization()
    return num_envs

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates outside ``inference_mode``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    actor = self.policy_learner.actor
    actor.train()
    for actor_td in actor_inputs:
      actor.update_normalization(actor_td)
    self._pending_norm_updates.clear()

  # ------------------------------------------------------------------
  # Main loop
  # ------------------------------------------------------------------

  def _init_logging(self) -> Path:
    log_dir = Path(
      "logs", self.cfg.experiment, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    configs = {"task_cfg": asdict(self.task), "runner_cfg": asdict(self.cfg)}
    (log_dir / "go2_cfg.json").write_text(json.dumps(configs, indent=2, default=str))
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name
      or f"{self.cfg.experiment.replace('_', '-')}-{log_dir.name}",
      config={"env_cfg": asdict(self.env.cfg), **configs},
    )
    return log_dir

  def _save(self, log_dir: Path) -> list[str]:
    world_model_path = str(log_dir / "world_model.pt")
    actor_path = str(log_dir / "actor.pt")
    critic_path = str(log_dir / "critic.pt")
    torch.save(
      {
        "dynamics": self._dynamics.state_dict(),
        "sim_context": self._sim_context.state_dict(),
      },
      world_model_path,
    )
    torch.save(self.policy_learner.actor.state_dict(), actor_path)
    files = [world_model_path, actor_path]
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      torch.save(critic.state_dict(), critic_path)
      files.append(critic_path)
    # The scan variant's goal is not the deployable command: no ONNX for it.
    if self.cfg.export_onnx and not self._representation.num_scan:
      try:
        filename = f"policy_{TASK_NAME}.onnx"
        _export_velocity(
          self.policy_learner.actor,
          self.env.unwrapped,
          str(log_dir),
          wandb.run.name if wandb.run is not None else "go2",
          filename,
          self._representation.proprio_term_widths(self._num_actions),
        )
        files.append(str(log_dir / filename))
      except Exception as e:  # an export failure must not kill training
        print(f"[WARN] ONNX export failed: {type(e).__name__}: {e}")
    return files

  def run(self) -> None:
    cfg = self.cfg
    log_dir = self._init_logging()
    self.env.reset()
    self.seed_sim_history()
    print(f"[INFO] Training for {cfg.max_iterations} iterations")

    should_train = Ratio(
      self.env.num_envs
      / cfg.wm.num_batches
      / cfg.wm.batch_size
      / cfg.wm.horizon
      * cfg.replay_ratio
    )
    num_collected_steps = 0
    run_start = start_time = time.time()
    wm_learn_time = policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor | float] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < max(cfg.wm.horizon, cfg.history_length):
          continue
        data = (
          self.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
          for _ in range(cfg.wm.num_batches)
        )
        starts = (
          sample_start(self.replay_buffer, cfg.history_length, cfg.policy.batch_size)
          for _ in range(cfg.policy.num_batches)
        )
        t0 = time.time()
        loss_dict.update(self.world_model_learner.update(data))
        wm_learn_time += time.time() - t0
        t0 = time.time()
        loss_dict.update(self.policy_learner.update(starts))
        policy_learn_time += time.time() - t0

      if step % cfg.log_interval == 0:
        elapsed = time.time() - start_time
        loss_dict["Perf/wall_clock_h"] = (time.time() - run_start) / 3600.0
        self.logger.log(
          it=log_count,
          total_it=cfg.max_iterations // cfg.log_interval,
          collect_time=elapsed - wm_learn_time - policy_learn_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )
        log_count += 1
        start_time = time.time()
        wm_learn_time = policy_learn_time = 0.0
        num_collected_steps = 0

      if step % cfg.save_interval == 0 or step == cfg.max_iterations - 1:
        if upload is not None:
          upload.result()  # log the previous version before overwriting its files
        upload = uploader.submit(log_model_artifact, self._save(log_dir))

    if upload is not None:
      upload.result()
    uploader.shutdown()
    close = getattr(self.env, "close", None)
    if close:
      close()
    wandb.finish()
