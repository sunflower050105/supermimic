"""PPO baseline on the SuperMimic Go2 envs, through mjlab's own trainer.

Registers two mjlab tasks and hands over to ``mjlab.scripts.train``:

- ``Supermimic-Go2-Velocity-Flat-PPO``: the flat env of ``train_go2_velocity.py``;
- ``Supermimic-Go2-Velocity-Stairs-PPO``: the stairs env of ``train_go2_stairs.py``.

The actor is blind and sees what the SuperMimic actor sees (10 noisy proprio
frames and the command); the critic is privileged (base velocity, noise-free
state and, on stairs, a height scan). The reward, terminations, randomization
and terrain curriculum are the SuperMimic env's, so the two learners differ
only in how they learn.

  WANDB_MODE=offline uv run src/supermimic/scripts/train_go2_ppo.py \\
      Supermimic-Go2-Velocity-Stairs-PPO --env.scene.num-envs 4096 \\
      --agent.run-name go2-stairs-ppo

Flags after the task id are mjlab's (``--agent.max-iterations``, ...).
"""

from __future__ import annotations

import mjlab.tasks  # noqa: F401  (populates mjlab's registry first)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scripts.train import main as mjlab_train_main
from mjlab.tasks.registry import list_tasks, register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from supermimic.go2.config import Go2StairsTaskCfg, Go2VelocityTaskCfg
from supermimic.go2.env_cfg import go2_ppo_env_cfg

FLAT_TASK = "Supermimic-Go2-Velocity-Flat-PPO"
STAIRS_TASK = "Supermimic-Go2-Velocity-Stairs-PPO"


def go2_ppo_runner_cfg(
  experiment_name: str, max_iterations: int
) -> RslRlOnPolicyRunnerCfg:
  """mjlab's Go1 velocity PPO settings, logged to the SuperMimic W&B project."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    wandb_project="supermimic-go2",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=max_iterations,
  )


def register_tasks() -> None:
  if FLAT_TASK in list_tasks():
    return
  for task_id, task, experiment, iterations in (
    (FLAT_TASK, Go2VelocityTaskCfg(), "go2_velocity_ppo", 5_000),
    # 5000 x 24 x 4096 = 492 M env steps, about the SuperMimic flat run's 410 M.
    (STAIRS_TASK, Go2StairsTaskCfg(), "go2_stairs_ppo", 5_000),
  ):
    register_mjlab_task(
      task_id=task_id,
      env_cfg=go2_ppo_env_cfg(task),
      play_env_cfg=go2_ppo_env_cfg(task, play=True),
      rl_cfg=go2_ppo_runner_cfg(experiment, iterations),
      runner_cls=VelocityOnPolicyRunner,
    )


def main() -> None:
  register_tasks()
  mjlab_train_main()


if __name__ == "__main__":
  main()
