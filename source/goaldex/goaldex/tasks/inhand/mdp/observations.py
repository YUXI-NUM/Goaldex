"""Observation terms for the privileged teacher ([G] Table 8).

All terms return (num_envs, D) tensors. The env-level term instances that hold randomized values are looked up by
their names in the event / action managers (names are fixed in `teacher_env_cfg.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .events import get_object_class_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions import RandomizedEMAJointPositionAction
    from .commands import GoalOrientationCommand


# ---------------------------------------------------------------- proprioception O_prop (81)
def remaining_time(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    """Time [s] remaining before the success-window timeout.

    ASSUMPTION: [G] Table 8 says "time remaining in the episode before timeout (seconds)". We interpret "timeout"
    as the success-window timeout (the effective episode horizon during continuous reorientation)."""
    cmd: GoalOrientationCommand = env.command_manager.get_term(command_name)
    return cmd.remaining_time.unsqueeze(-1)


# ---------------------------------------------------------------- goal O_goal (11)
def goal_position(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, :3]


def goal_orientation(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    return env.command_manager.get_command(command_name)[:, 3:7]


def goal_quat_diff(
    env: ManagerBasedRLEnv, command_name: str = "object_pose", asset_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Rotation between object and goal: q_obj ⊗ q_goal^{-1} (same convention as Isaac Lab / [R])."""
    obj: RigidObject = env.scene[asset_cfg.name]
    goal = env.command_manager.get_command(command_name)[:, 3:7]
    return math_utils.quat_mul(obj.data.root_quat_w, math_utils.quat_conjugate(goal))


# ---------------------------------------------------------------- system state O_state (110)
def object_pos_e(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    obj: RigidObject = env.scene[asset_cfg.name]
    return obj.data.root_pos_w - env.scene.env_origins


def object_quat(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_quat_w


def object_velocities(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    obj: RigidObject = env.scene[asset_cfg.name]
    return torch.cat((obj.data.root_lin_vel_w, obj.data.root_ang_vel_w), dim=-1)


def object_scale(env: ManagerBasedRLEnv, event_name: str = "object_scale") -> torch.Tensor:
    return env.event_manager.get_term_cfg(event_name).func.scales


class object_mass(ManagerTermBase):
    """Object mass [kg] after startup randomization.

    Cached (mass only changes at startup). The cache is invalidated on reset because the observation manager
    already evaluates every term once at construction time, i.e. *before* the startup randomization."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._mass = None

    def reset(self, env_ids=None):
        self._mass = None

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
        if self._mass is None:
            obj: RigidObject = env.scene[asset_cfg.name]
            self._mass = obj.root_physx_view.get_masses().to(env.device).view(env.num_envs, -1)[:, :1].clone()
        return self._mass


def contact_forces(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Net contact forces of all bodies tracked by a contact sensor, flattened: (N, num_bodies * 3)."""
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    return sensor.data.net_forces_w.flatten(1)


def joint_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.joint_vel


def robot_scale(env: ManagerBasedRLEnv) -> torch.Tensor:
    """ASSUMPTION: robot scale is not randomized (Isaac Lab cannot rescale articulations per env), so this is a
    constant (1, 1, 1). Kept to match the 110-dim layout of [G] Table 8."""
    return torch.ones(env.num_envs, 3, device=env.device)


def joint_torques(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.applied_torque


def actuator_gains(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.cat((robot.data.joint_stiffness, robot.data.joint_damping), dim=-1)


def scene_gravity(env: ManagerBasedRLEnv, event_name: str = "gravity") -> torch.Tensor:
    g = env.event_manager.get_term_cfg(event_name).func.gravity
    return g.unsqueeze(0).expand(env.num_envs, 3)


def external_wrench(env: ManagerBasedRLEnv, event_name: str = "object_impulses") -> torch.Tensor:
    term = env.event_manager.get_term_cfg(event_name).func
    return torch.cat((term.forces, term.torques), dim=-1)


def ema_alpha(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term: RandomizedEMAJointPositionAction = env.action_manager.get_term(action_name)
    return term.alpha.unsqueeze(-1)


def action_delay(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term: RandomizedEMAJointPositionAction = env.action_manager.get_term(action_name)
    return term.delay_steps.float().unsqueeze(-1)


# ---------------------------------------------------------------- object class O_class (5)
def object_class_one_hot(env: ManagerBasedRLEnv, num_classes: int, asset_name: str = "object") -> torch.Tensor:
    ids = get_object_class_ids(env, asset_name)
    return torch.nn.functional.one_hot(ids, num_classes).float()
