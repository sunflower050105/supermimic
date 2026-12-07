"""Train a Go2 velocity tracker with SuperMimic (world model + BPTT).

  uv run src/supermimic/scripts/train_go2_velocity.py --runner.run_name go2_v0

Every field of ``Go2VelocityTaskCfg`` and ``Go2VelocityRunnerCfg`` is a flag,
e.g. ``--task.command.lin_vel_x -1.0 2.0`` or ``--runner.action_noise_std 0``.
See docs/go2_velocity.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mjlab
import mjlab.tasks  # noqa: F401  (registers mjlab tasks before supermimic.tasks loads)
import tyro

from supermimic.go2.config import Go2VelocityTaskCfg
from supermimic.go2.env_cfg import go2_velocity_env_cfg
from supermimic.go2.runner import Go2VelocityRunner, Go2VelocityRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device


@dataclass
class TrainGo2Config:
  task: Go2VelocityTaskCfg = field(default_factory=Go2VelocityTaskCfg)
  runner: Go2VelocityRunnerCfg = field(default_factory=Go2VelocityRunnerCfg)
  num_envs: int = 4096
  """Simulator envs per GPU (Table A.5)."""
  device: str | None = None


def main() -> None:
  args = tyro.cli(TrainGo2Config, config=mjlab.TYRO_FLAGS)
  device = setup_device(args.device)
  env = create_env(go2_velocity_env_cfg(args.task), args.num_envs, device)
  Go2VelocityRunner(env, args.runner, args.task, device=device).run()


if __name__ == "__main__":
  main()
