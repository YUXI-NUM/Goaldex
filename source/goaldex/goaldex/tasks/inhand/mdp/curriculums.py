"""Performance-based curriculum of [V] Sec. III-A3 (reused by [G] App. B.1).

Three components scale with the moving average of consecutive successes over all envs:
  1. regularization-penalty weights grow from 0 to their final values,
  2. the random action latency grows,
  3. the allowed time window between consecutive successes shrinks.

ASSUMPTION (schedule not given in [V]/[G]):
    p = clip((CS_avg - cs_start) / (cs_target - cs_start), 0, 1)
    penalty_scale = p ** penalty_power
where CS_avg is an exponential moving average (factor ``ema``) of the consecutive-success count of episodes that
just ended. The warm-up deadzone ``cs_start`` and convex ramp ``penalty_power > 1`` prevent the heavy Table IX
penalties (e.g. action_magnitude -0.80, joint_torques -50.0) from overwhelming orientation_tracking before the
policy learns to hold and rotate the object ([V] Fig. 5: premature regularization collapses CS to zero).
Because p can also *decrease*, the curriculum remains self-regulating ([V] Sec. IV-C2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions import RandomizedEMAJointPositionAction
    from .commands import GoalOrientationCommand


_DEFAULTS = {
    "command_name": "object_pose",
    "action_name": "joint_pos",
    "cs_start": 2.0,
    "cs_target": 25.0,
    "penalty_power": 2.0,
    "ema": 0.99,
    "window_range_s": (20.0, 10.0),
}


class performance_curriculum(ManagerTermBase):
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = {**_DEFAULTS, **cfg.params}
        self._params = p
        # final penalty weights = the weights written in the reward config
        self.final_weights = {n: env.reward_manager.get_term_cfg(n).weight for n in p["penalty_terms"]}
        self.cs_avg = 0.0
        self.progress = 0.0
        self.penalty_scale = 0.0
        self._apply(env, p)

    def state_dict(self) -> dict[str, float]:
        """Curriculum state, stored in checkpoints so that a resumed run does not restart the curriculum."""
        return {"cs_avg": self.cs_avg, "progress": self.progress, "penalty_scale": self.penalty_scale}

    def load_state_dict(self, state: dict[str, float]):
        self.cs_avg = float(state["cs_avg"])
        self.progress = float(state["progress"])
        self.penalty_scale = float(state.get("penalty_scale", self.progress ** self._params["penalty_power"]))
        self._apply(self._env, self._params)

    def _apply(self, env: ManagerBasedRLEnv, p: dict):
        x = self.progress
        ps = self.penalty_scale
        for name, w in self.final_weights.items():
            term_cfg = env.reward_manager.get_term_cfg(name)
            term_cfg.weight = ps * w
            env.reward_manager.set_term_cfg(name, term_cfg)
        act: RandomizedEMAJointPositionAction = env.action_manager.get_term(p["action_name"])
        act.max_delay_steps = int(round(x * act.cfg.max_delay_steps_cap))
        cmd: GoalOrientationCommand = env.command_manager.get_term(p["command_name"])
        w0, w1 = p["window_range_s"]
        cmd.success_window_s = w0 + x * (w1 - w0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        penalty_terms: list[str],
        command_name: str = "object_pose",
        action_name: str = "joint_pos",
        cs_start: float = 2.0,
        cs_target: float = 25.0,
        penalty_power: float = 2.0,
        ema: float = 0.99,
        window_range_s: tuple[float, float] = (20.0, 10.0),
    ) -> dict[str, float]:
        cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
        if len(env_ids) > 0 and env.common_step_counter > 0:
            # called *before* the command term resets its metrics -> these are the episodes' final values
            cs = cmd.metrics["consecutive_success"][env_ids].mean().item()
            self.cs_avg = ema * self.cs_avg + (1.0 - ema) * cs
            denom = max(cs_target - cs_start, 1.0e-6)
            self.progress = float(min(max((self.cs_avg - cs_start) / denom, 0.0), 1.0))
            self.penalty_scale = float(self.progress ** penalty_power)
            self._apply(env, self._params)
        return {
            "cs_avg": self.cs_avg,
            "progress": self.progress,
            "penalty_scale": self.penalty_scale,
            "window_s": cmd.success_window_s,
        }
