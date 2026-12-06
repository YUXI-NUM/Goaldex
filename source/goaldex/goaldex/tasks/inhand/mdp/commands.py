"""Goal orientation command for continuous in-hand reorientation.

Behaviour follows the goal-conditioned MDP of [V] Sec. III-A1 / App. B-A1 (used unchanged by [G] App. B.1):
  * a goal orientation in SO(3) is sampled; a constant goal *position* is kept above the palm ([G] Table 8),
  * when the orientation error drops below the success threshold, a new goal is sampled immediately,
  * per-env counters track consecutive successes and time since the last success (for the success-window
    termination, the remaining-time observation and the time-to-success metric).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class GoalOrientationCommand(CommandTerm):
    cfg: GoalOrientationCommandCfg

    def __init__(self, cfg: GoalOrientationCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.object: RigidObject = env.scene[cfg.asset_name]
        self.step_dt = env.step_dt

        offset = torch.tensor(cfg.init_pos_offset, dtype=torch.float, device=self.device)
        self.pos_command_e = self.object.data.default_root_state[:, :3] + offset
        self.pos_command_w = self.pos_command_e + env.scene.env_origins
        self.quat_command_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.quat_command_w[:, 0] = 1.0

        # success window (seconds); narrowed by the curriculum ([V] Sec. III-A3)
        self.success_window_s: float = cfg.success_window_s
        # flags of the current step (valid after `compute`)
        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # time-to-success statistics (accumulated over the lifetime of the env, read by eval scripts)
        self.tts_sum = torch.zeros(self.num_envs, device=self.device)
        self.tts_count = torch.zeros(self.num_envs, device=self.device)
        # external-success mode ([G] Sec. 4 student evaluation): the caller decides when a goal is "done"
        self._pending_update = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pending_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["consecutive_success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["time_since_success"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"GoalOrientationCommand(threshold={self.cfg.success_threshold} rad, window={self.success_window_s} s)"

    @property
    def command(self) -> torch.Tensor:
        """Goal pose in the env frame: (x, y, z, qw, qx, qy, qz). Shape (num_envs, 7)."""
        return torch.cat((self.pos_command_e, self.quat_command_w), dim=-1)

    @property
    def remaining_time(self) -> torch.Tensor:
        return (self.success_window_s - self.metrics["time_since_success"]).clamp(min=0.0)

    def orientation_error(self) -> torch.Tensor:
        return math_utils.quat_error_magnitude(self.object.data.root_quat_w, self.quat_command_w)

    def request_goal_update(self, update: torch.Tensor, success: torch.Tensor):
        """External-success mode only. Mark envs whose goal must be replaced at the next env step (before the
        observations are computed); ``success`` tells whether that counts as a success (else: prediction failure,
        the goal is discarded without credit). Both are bool tensors of shape (num_envs,)."""
        self._pending_update |= update
        self._pending_success |= update & success

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        self._pending_update[ids] = False
        self._pending_success[ids] = False
        return super().reset(env_ids)

    def _update_metrics(self):
        err = self.orientation_error()
        self.metrics["orientation_error"] = err
        if self.cfg.external_success:
            self.success = self._pending_success.clone()
        else:
            self.success = err < self.cfg.success_threshold
        self.metrics["consecutive_success"] += self.success.float()
        self.metrics["time_since_success"] += self.step_dt
        tss = self.metrics["time_since_success"]
        self.tts_sum += torch.where(self.success, tss, torch.zeros_like(tss))
        self.tts_count += self.success.float()
        self.metrics["time_since_success"] = torch.where(self.success, torch.zeros_like(tss), tss)

    def _resample_command(self, env_ids: Sequence[int]):
        # ASSUMPTION: goals sampled uniformly on SO(3) ([G] Sec. 3.1: G = SO(3)); Isaac Lab's default
        # in-hand command instead composes two random rotations about the x- and y-axes.
        quat = math_utils.random_orientation(len(env_ids), device=self.device)
        self.quat_command_w[env_ids] = math_utils.quat_unique(quat) if self.cfg.make_quat_unique else quat

    def _update_command(self):
        if self.cfg.external_success:
            ids = self._pending_update.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                self._resample(ids)
            self._pending_update[:] = False
            self._pending_success[:] = False
        elif self.cfg.update_goal_on_success:
            ids = self.success.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                self._resample(ids)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                from isaaclab.markers import VisualizationMarkers
                from isaaclab.markers.config import FRAME_MARKER_CFG

                marker_cfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/goal_orientation")
                marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
                self.goal_visualizer = VisualizationMarkers(marker_cfg)
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        offset = torch.tensor(self.cfg.marker_pos_offset, device=self.device)
        self.goal_visualizer.visualize(translations=self.pos_command_w + offset, orientations=self.quat_command_w)


@configclass
class GoalOrientationCommandCfg(CommandTermCfg):
    class_type: type = GoalOrientationCommand

    # goals are only resampled on success (never on time)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    asset_name: str = MISSING
    init_pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Offset of the (constant) goal position w.r.t. the object's default root position."""

    success_threshold: float = 0.1
    """Training success threshold [rad] ([V] Table IX: eps_success = 0.1 rad). Evaluation uses 0.4 rad ([G] Sec. 4)."""

    success_window_s: float = 10.0
    """Initial value of the success window [s]; the curriculum narrows it to its final value."""

    update_goal_on_success: bool = True

    external_success: bool = False
    """If True, successes/goal changes are only triggered through :meth:`request_goal_update` (student evaluation,
    [G] Sec. 4: success = predicted completion AND true error below threshold)."""
    make_quat_unique: bool = False
    marker_pos_offset: tuple[float, float, float] = (0.0, -0.12, 0.08)
