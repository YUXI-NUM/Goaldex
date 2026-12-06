"""Observations of the visual student ([G] Table 10) and its auxiliary targets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

from goaldex.assets import HAND_MASKING_DATA_PATH, OBJECT_SPLAT_DIRS
from goaldex.renderer import (
    DEFAULT_AUGMENTATIONS,
    DiscretizedJointPositionsMasker,
    MultiObjectSplatRenderer,
    augment_images,
    binary_opening,
)
from goaldex.renderer.multi_splat_renderer import VISERDEX_CAMERA_ROT_ROS

from .events import get_object_class_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class splat_images(ManagerTermBase):
    """Current and goal RGB images rendered with 3DGS. Output ``(N, 2, 3, H, W)`` uint8: ``[:, 0]`` = I_t, ``[:, 1]`` = I_g.

    Current image ([G] Sec. 3.4, [V] Sec. III-C):
      object-only 3DGS render at the simulated object pose and per-env scale, pre-rasterisation splat
      augmentation ([V] Table I), pixels behind the hand removed with [R]'s pre-computed hand-depth table,
      binary opening ([R] always applies it), optional image-space ISO noise + motion blur (ASSUMPTION).
    Visual delay ([G] App. B.4; ASSUMPTION on the model): with probability ``hold_prob`` the previous image is
      kept (zero-order hold), at most ``hold_max`` steps in a row.
    Goal image (ASSUMPTION, see spec Sec. 3.1): rendered once per new goal at the goal pose (constant goal position,
      goal orientation) with the env's object scale, without hand occlusion and without augmentation.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.object: RigidObject = env.scene[p.get("object_cfg", SceneEntityCfg("object")).name]
        self.robot: Articulation = env.scene[p.get("robot_cfg", SceneEntityCfg("robot")).name]
        self.command_name = p.get("command_name", "object_pose")
        self.H = self.W = int(p.get("image_size", 120))
        self.splat_augment = bool(p.get("splat_augment", True))
        self.image_augment = bool(p.get("image_augment", True))
        self.hold_prob = float(p.get("hold_prob", 0.0))
        self.hold_max = int(p.get("hold_max", 0))
        self.renderer = MultiObjectSplatRenderer(
            OBJECT_SPLAT_DIRS,
            env.device,
            width=self.W,
            height=self.H,
            augmentations=DEFAULT_AUGMENTATIONS if self.splat_augment else None,
            batch_size=int(p.get("render_batch_size", 64)),
        )
        self.masker = None
        if p.get("hand_mask", True):
            self.masker = DiscretizedJointPositionsMasker(
                p.get("masking_data_path", HAND_MASKING_DATA_PATH),
                self.robot.joint_names,
                env.device,
                storage_device=p.get("masking_storage_device", "cpu"),
            )
        self.class_ids = get_object_class_ids(env)
        self.scale_term = env.event_manager.get_term_cfg("object_scale").func
        N = env.num_envs
        self.current = torch.zeros(N, 3, self.H, self.W, dtype=torch.uint8, device=env.device)
        self.goal = torch.zeros_like(self.current)
        self._goal_quat = torch.zeros(N, 4, device=env.device)
        self._needs_goal = torch.ones(N, dtype=torch.bool, device=env.device)
        self._fresh = torch.ones(N, dtype=torch.bool, device=env.device)
        self.hold_count = torch.zeros(N, dtype=torch.long, device=env.device)
        self.held = torch.zeros(N, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._needs_goal[ids] = True
        self._fresh[ids] = True
        self.hold_count[ids] = 0

    @staticmethod
    def _to_uint8(x: torch.Tensor) -> torch.Tensor:
        return (x * 255.0).round().to(torch.uint8)

    def render_current(self, ids: torch.Tensor, augment: bool) -> torch.Tensor:
        env = self._env
        pos = self.object.data.root_pos_w[ids] - env.scene.env_origins[ids]
        quat = self.object.data.root_quat_w[ids]
        rgb, depth = self.renderer.render(
            self.class_ids[ids], pos, quat, self.scale_term.scales[ids], augment=augment and self.splat_augment
        )
        rgb = rgb.masked_fill((depth >= 1.0).expand_as(rgb), 0.0)  # [R] preprocess_images
        if self.masker is not None:
            rgb = self.masker.apply(rgb, depth, self.robot.data.joint_pos[ids])
        rgb = binary_opening(rgb)
        if augment and self.image_augment:
            rgb = augment_images(rgb)
        return rgb

    def render_goal(self, ids: torch.Tensor) -> torch.Tensor:
        cmd = self._env.command_manager.get_term(self.command_name)
        rgb, depth = self.renderer.render(
            self.class_ids[ids], cmd.pos_command_e[ids], cmd.quat_command_w[ids], self.scale_term.scales[ids], augment=False
        )
        return rgb.masked_fill((depth >= 1.0).expand_as(rgb), 0.0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "object_pose",
        image_size: int = 120,
        splat_augment: bool = True,
        image_augment: bool = True,
        hand_mask: bool = True,
        masking_data_path: str = HAND_MASKING_DATA_PATH,
        masking_storage_device: str = "cpu",
        hold_prob: float = 0.0,
        hold_max: int = 0,
        render_batch_size: int = 64,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # parameters are consumed in __init__; the signature only declares them for the manager's checks
        cmd = env.command_manager.get_term(self.command_name)
        # -- goal images (only where the goal changed)
        changed = self._needs_goal | (cmd.quat_command_w != self._goal_quat).any(dim=-1)
        ids = changed.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() > 0:
            self.goal[ids] = self._to_uint8(self.render_goal(ids))
            self._goal_quat[ids] = cmd.quat_command_w[ids]
            self._needs_goal[ids] = False
        # -- current images with zero-order-hold visual delay
        hold = (torch.rand(env.num_envs, device=env.device) < self.hold_prob) & (self.hold_count < self.hold_max)
        hold &= ~self._fresh
        ids = (~hold).nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() > 0:
            self.current[ids] = self._to_uint8(self.render_current(ids, augment=True))
        self.hold_count = torch.where(hold, self.hold_count + 1, torch.zeros_like(self.hold_count))
        self.held = hold
        self._fresh[:] = False
        return torch.stack((self.current, self.goal), dim=1)


def relative_orientation_cam(
    env: ManagerBasedRLEnv,
    command_name: str = "object_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    camera_rot: tuple = VISERDEX_CAMERA_ROT_ROS,
) -> torch.Tensor:
    """Target of the task-completion head: q_rel^cam = q_cam^-1 (q_goal q_obj^-1) q_cam, with w >= 0 (spec Sec. 3.3)."""
    obj: RigidObject = env.scene[asset_cfg.name]
    q_goal = env.command_manager.get_term(command_name).quat_command_w
    q = math_utils.quat_mul(q_goal, math_utils.quat_inv(obj.data.root_quat_w))
    q_cam = torch.tensor(camera_rot, device=env.device).expand_as(q)
    q = math_utils.quat_mul(math_utils.quat_inv(q_cam), math_utils.quat_mul(q, q_cam))
    return math_utils.quat_unique(math_utils.normalize(q))


def orientation_error_rad(env: ManagerBasedRLEnv, command_name: str = "object_pose") -> torch.Tensor:
    """d_theta between object and goal orientation (contrastive target, [G] Sec. 3.3)."""
    return env.command_manager.get_term(command_name).orientation_error().unsqueeze(-1)
