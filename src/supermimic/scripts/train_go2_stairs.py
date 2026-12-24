"""Train a Go2 velocity tracker on stairs with SuperMimic (world model + BPTT).

Blind (the world model and the actor see only proprioception):

  uv run src/supermimic/scripts/train_go2_stairs.py --runner.run_name go2-stairs-blind

Privileged upper bound (a height scan of the known terrain goes to the world
model, the critic and the actor):

  uv run src/supermimic/scripts/train_go2_stairs.py --task.stairs.height-scan True \\
      --runner.run_name go2-stairs-scan

Every field of ``Go2StairsTaskCfg`` and ``Go2VelocityRunnerCfg`` is a flag, as
in ``train_go2_velocity.py``. See docs/go2_velocity.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mjlab
import mjlab.tasks  # noqa: F401  (registers mjlab tasks before supermimic.tasks loads)
import tyro

from supermimic.go2.config import Go2StairsTaskCfg
from supermimic.go2.env_cfg import go2_velocity_env_cfg
from supermimic.go2.runner import Go2VelocityRunner, Go2VelocityRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device


def _stairs_runner_cfg() -> Go2VelocityRunnerCfg:
  # The flat run plateaued within about 25k iterations; the terrain curriculum
  # needs longer to climb its ten rows.
  return Go2VelocityRunnerCfg(experiment="go2_stairs", max_iterations=50_000)


@dataclass
class TrainGo2StairsConfig:
  task: Go2StairsTaskCfg = field(default_factory=Go2StairsTaskCfg)
  runner: Go2VelocityRunnerCfg = field(default_factory=_stairs_runner_cfg)
  num_envs: int = 4096
  device: str | None = None


def main() -> None:
  args = tyro.cli(TrainGo2StairsConfig, config=mjlab.TYRO_FLAGS)
  device = setup_device(args.device)
  env = create_env(go2_velocity_env_cfg(args.task), args.num_envs, device)
  Go2VelocityRunner(env, args.runner, args.task, device=device).run()


if __name__ == "__main__":
  main()
