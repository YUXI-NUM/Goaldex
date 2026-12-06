"""Termination terms ([V] App. B-A1c): object drop, no success within the time window, 50 consecutive successes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import GoalOrientationCommand


def object_dropped(
    env: ManagerBasedRLEnv,
    threshold: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """ASSUMPTION: "object falls from the hand" detected as distance(robot root, object) > 0.3 m, as in [R]."""
    robot = env.scene[asset_cfg.name]
    obj = env.scene[object_cfg.name]
    return torch.norm(robot.data.root_pos_w - obj.data.root_pos_w, dim=-1) > threshold


def success_window_exceeded(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return cmd.metrics["time_since_success"] > cmd.success_window_s


def max_consecutive_success(env: ManagerBasedRLEnv, num_success: int = 50, command_name: str = "object_pose"):
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return cmd.metrics["consecutive_success"] >= num_success
