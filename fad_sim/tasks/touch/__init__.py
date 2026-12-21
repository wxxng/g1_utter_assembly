"""Touch-the-tabletop smoke task for G1 + Sharpa on Isaac Lab 3 / Newton (W2)."""
import gymnasium as gym

from . import agents

TASK_ID = "Fad-G1Sharpa-Touch-Direct"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.touch_env:TouchEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.touch_env_cfg:TouchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TouchPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
