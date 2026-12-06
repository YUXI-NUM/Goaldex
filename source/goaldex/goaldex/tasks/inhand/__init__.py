"""GoalDex in-hand reorientation tasks (Allegro hand, 5-object set)."""

import gymnasium as gym

gym.register(
    id="GoalDex-Teacher-Allegro-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teacher_env_cfg:GoalDexTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_teacher_cfg:GoalDexTeacherPPORunnerCfg",
    },
)

gym.register(
    id="GoalDex-Teacher-Allegro-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.teacher_env_cfg:GoalDexTeacherEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_teacher_cfg:GoalDexTeacherPPORunnerCfg",
    },
)

gym.register(
    id="GoalDex-Student-Allegro-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_env_cfg:GoalDexStudentEnvCfg",
        "student_cfg_entry_point": f"{__name__}.agents.student_cfg:GoalDexStudentDAggerCfg",
    },
)

gym.register(
    id="GoalDex-Student-Allegro-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.student_env_cfg:GoalDexStudentEnvCfg_PLAY",
        "student_cfg_entry_point": f"{__name__}.agents.student_cfg:GoalDexStudentDAggerCfg",
    },
)
