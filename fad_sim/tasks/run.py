"""Isaac Lab's unified RL entrypoint with the fad_sim tasks registered.

  python -m fad_sim.tasks.run train --task Fad-G1Sharpa-Touch-Direct --num_envs 4096 --max_iterations 300
  python -m fad_sim.tasks.run zero  --task Fad-G1Sharpa-Touch-Direct --num_envs 16 --max_steps 200 --viz none
  python -m fad_sim.tasks.run play  --task Fad-G1Sharpa-Touch-Direct --num_envs 16 --checkpoint ...

The first word picks the entrypoint (train | play | zero | random); the rest goes to Isaac Lab as is.
"""
import sys

import fad_sim.tasks  # noqa: F401  (registers the tasks)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "play", "zero", "random"):
        print(__doc__)
        return 2
    from isaaclab_rl.entrypoints import dispatch
    fn = {"train": dispatch.run_train_cli, "play": dispatch.run_play_cli,
          "zero": dispatch.run_zero_agent_cli, "random": dispatch.run_random_agent_cli}[argv[0]]
    return fn(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
