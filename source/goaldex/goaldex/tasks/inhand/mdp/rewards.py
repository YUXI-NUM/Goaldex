"""Reward terms of [V] Table IX (reused by [G] App. B.1).

Isaac Lab's RewardManager returns ``weight * term * step_dt``; weights in the env cfg are the table values.
Sign convention: terms return non-negative magnitudes; penalty weights are negative.
ASSUMPTION: Table IX prints both a negative weight and a negative expression (e.g. -20.0 and -||.||^2); we read
this as a penalty (negative weight times positive magnitude), not as a reward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

    from .commands import GoalOrientationCommand


class termination_term_penalty(ManagerTermBase):
    """1 for each listed termination term that fires at the current step (0 on episodic time-outs).

    Same contract as Isaac Lab's ``is_terminated_term``, but independent of the Isaac Lab version. In Isaac Lab 2.3.0
    (the server's regrind env) ``TerminationManager._term_dones`` is a *last-episode* buffer: a row is overwritten only
    when some term fires, and ``get_term()`` returns that buffer. After an env drops the object,
    ``get_term("object_dropped")`` therefore stays True through the whole next episode, and ``is_terminated_term``
    keeps paying the drop penalty every step until that env terminates for another reason. When two terms fire in
    the same step, 2.3.0 also keeps only the last one. Isaac Lab 2.3.2 fixed both (``get_term`` returns the current
    step and the last-episode stats live in ``_last_episode_dones``).

    Here the termination functions are re-evaluated on the current state instead. ``ManagerBasedRLEnv.step`` runs the
    reward manager right after the termination manager and before any reset, so this equals the step's value.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        tm = env.termination_manager
        names = tm.find_terms(cfg.params.get("term_keys", ".*"))
        self._term_cfgs = [tm.get_term_cfg(n) for n in names]
        for name, term_cfg in zip(names, self._term_cfgs):
            if isinstance(term_cfg.func, ManagerTermBase):  # re-calling a stateful term could advance its state
                raise ValueError(f"termination_term_penalty supports function terms only; '{name}' is class-based.")

    def __call__(self, env: ManagerBasedRLEnv, term_keys: str | list[str] = ".*") -> torch.Tensor:
        value = torch.zeros(env.num_envs, device=env.device)
        for term_cfg in self._term_cfgs:
            value += term_cfg.func(env, **term_cfg.params).float()
        return value * (~env.termination_manager.time_outs).float()


def orientation_tracking(env: ManagerBasedRLEnv, command_name: str = "object_pose", eps: float = 0.1) -> torch.Tensor:
    """(d(θ) + ε)^-1, ε = 0.1."""
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return 1.0 / (cmd.orientation_error() + eps)


def success_bonus(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    """1(d(θ) <= ε_success), ε_success = 0.1 rad (the command's threshold)."""
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return (cmd.orientation_error() <= cmd.cfg.success_threshold).float()


def object_distance_l2(
    env: ManagerBasedRLEnv, command_name: str = "object_pose", object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """||p_robot - p_obj||_2 (Euclidean L2 norm, unsquared, matching [V] Table IX and Isaac Lab `track_pos_l2`).

    ASSUMPTION: p_robot is taken as the constant reference point above the palm (the goal position of [G] Table 8)
    rather than the robot root link, so the penalty is zero when the object rests at its nominal location."""
    obj: RigidObject = env.scene[object_cfg.name]
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return torch.norm(obj.data.root_pos_w - cmd.pos_command_w, p=2, dim=-1)


def object_lin_vel_l2(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[object_cfg.name].data.root_lin_vel_w), dim=-1)


def joint_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.joint_vel), dim=-1)


def action_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.action), dim=-1)


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=-1)


def joint_work(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Σ |τ · q̇| (sum of absolute per-joint mechanical power, as written in [V] Table IX)."""
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(robot.data.applied_torque * robot.data.joint_vel), dim=-1)


def joint_torques_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.applied_torque), dim=-1)
