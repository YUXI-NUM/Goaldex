"""Action term: normalized joint position targets -> joint limits -> EMA low-pass, with per-env randomized EMA
weight and action delay.

[G] App. B.1: "the policy predicts normalized joint position targets a_t that are scaled to the robot joint limits
and smoothed using a low-pass EMA: â_t = (1-α) â_{t-1} + α a_t".
[V] App. B-A1a: α is randomized in (0.08, 0.2).  [V] Sec. III-A3: random action latency increased by curriculum.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import EMAJointPositionToLimitsActionCfg
from isaaclab.envs.mdp.actions.joint_actions_to_limits import EMAJointPositionToLimitsAction
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class RandomizedEMAJointPositionAction(EMAJointPositionToLimitsAction):
    cfg: RandomizedEMAJointPositionActionCfg

    def __init__(self, cfg: RandomizedEMAJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n = env.num_envs
        # per-env EMA weight (overrides the scalar alpha of the parent class)
        self._alpha = torch.full((n, 1), float(sum(cfg.alpha_range) / 2.0), device=self.device)
        # per-env action delay in policy steps; upper bound controlled by the curriculum
        self.max_delay_steps: int = cfg.max_delay_steps_init
        self.delay_steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self._queue = torch.zeros(n, cfg.max_delay_steps_cap + 1, self.action_dim, device=self.device)
        self._env_arange = torch.arange(n, device=self.device)

    @property
    def alpha(self) -> torch.Tensor:
        return self._alpha.squeeze(-1)

    def process_actions(self, actions: torch.Tensor):
        # FIFO queue of raw policy actions; index 0 is the newest
        self._queue = torch.roll(self._queue, shifts=1, dims=1)
        self._queue[:, 0] = actions
        delayed = self._queue[self._env_arange, self.delay_steps]
        super().process_actions(delayed)
        # keep the *undelayed* policy output as `raw_actions` (used by action-rate style terms)
        self._raw_actions[:] = actions

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = self._env_arange
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        lo, hi = self.cfg.alpha_range
        self._alpha[env_ids, 0] = torch.rand(n, device=self.device) * (hi - lo) + lo
        self.delay_steps[env_ids] = torch.randint(0, self.max_delay_steps + 1, (n,), device=self.device)
        # fill the delay queue with the action that reproduces the current joint configuration
        q = self._asset.data.joint_pos[env_ids][:, self._joint_ids]
        limits = self._asset.data.soft_joint_pos_limits[env_ids][:, self._joint_ids]
        a0 = 2.0 * (q - limits[..., 0]) / (limits[..., 1] - limits[..., 0]) - 1.0
        self._queue[env_ids] = a0.unsqueeze(1)


@configclass
class RandomizedEMAJointPositionActionCfg(EMAJointPositionToLimitsActionCfg):
    class_type: type = RandomizedEMAJointPositionAction

    alpha: float = 0.14  # placeholder for the parent class; replaced by per-env samples from `alpha_range`
    alpha_range: tuple[float, float] = (0.08, 0.2)
    max_delay_steps_init: int = 0
    max_delay_steps_cap: int = 2
    """ASSUMPTION: maximum action latency of 2 policy steps (~67 ms @ 30 Hz); [V] does not give the value."""
