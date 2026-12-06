"""Batched 3DGS rendering of the in-hand object for many envs with different objects / scales.

Follows ViserDex's ``GaussianSplatCamera`` + ``gaussian_splat_image_to_pose`` ([R], BSD-3) but without the
SensorBase plumbing:

* the splat of each object lives in the object's body frame; the camera pose is expressed in that frame
  (``viewmat = T_cam<-env @ T_env<-obj``), exactly what [R] does by moving the camera into the object frame;
* per-env object scale is applied through the view matrix, ``V~ = V . S`` ([G] App. B.2). gsplat projects
  means with ``R m + t`` and covariances with ``R Sigma R^T`` for a general 3x3 ``R``, so this is an exact affine
  scaling of the Gaussians. (Only the view direction used for SH evaluation is computed in the unscaled frame.)
* each env may use a different object; envs are grouped by object id and rendered with per-camera colour
  coefficients so that every env gets its own augmentation sample.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from gsplat.rendering import rasterization
from plyfile import PlyData

import isaaclab.utils.math as math_utils

from .splat_augmentations import SplatAugmenter


def load_splat_ply(path: str, device: str) -> dict[str, torch.Tensor]:
    """Same parsing as [R] ``viserdex.utils.load_utils.load_splat_file``."""
    v = PlyData.read(path)["vertex"]

    def t(*cols):
        return torch.tensor(np.vstack([v[c] for c in cols]).T, dtype=torch.float32, device=device)

    shN = t(*[f"f_rest_{i}" for i in range(45)]).reshape(-1, 3, 15).permute(0, 2, 1).contiguous()
    return {
        "means3d": t("x", "y", "z"),
        "sh0": t("f_dc_0", "f_dc_1", "f_dc_2").unsqueeze(1),
        "shN": shN,
        "opacities": torch.sigmoid(t("opacity").squeeze(1)),
        "scales": torch.exp(t("scale_0", "scale_1", "scale_2")),
        "quats": t("rot_0", "rot_1", "rot_2", "rot_3"),
    }


# [R] inhand_env_cfg.py: camera on a static "base" prim at the env origin; extrinsics from the real
# camera-robot calibration (ROS convention: +Z forward, -Y up).
VISERDEX_CAMERA_POS = (-0.14602209, 0.03251047, 0.87840962)
VISERDEX_CAMERA_ROT_ROS = (-0.17201962, 0.68861653, -0.67576702, 0.19888554)


def viserdex_intrinsics(width: int = 120, height: int = 120) -> list[list[float]]:
    """[R] crops a 300x300 window at (220, 180) out of the 640x480 image (f = 615 px) and resizes it to 120x120;
    this is the equivalent pinhole model (same formulas as ``GaussianSplatCamera._compute_intrinsic_matrices``)."""
    focal_cm, h_ap = 24.0, 300 * 24.0 / 615.0
    h_off, v_off = -(220.0 + 150.0 - 320.0) / 615.0, -(180.0 + 150.0 - 240.0) / 615.0
    fx = width * focal_cm / h_ap
    fy = height * focal_cm / (h_ap * height / width)
    return [[fx, 0.0, h_off * fx + width / 2], [0.0, fy, v_off * fy + height / 2], [0.0, 0.0, 1.0]]


class MultiObjectSplatRenderer:
    def __init__(
        self,
        splat_dirs: list[str],
        device: str,
        width: int = 120,
        height: int = 120,
        camera_pos: tuple = VISERDEX_CAMERA_POS,
        camera_rot_ros: tuple = VISERDEX_CAMERA_ROT_ROS,
        intrinsics: list[list[float]] | None = None,
        clipping_range: tuple[float, float] = (0.1, 20.0),  # [R]
        augmentations: list | None = None,
        batch_size: int = 64,
    ):
        self.device = device
        self.width, self.height = width, height
        self.near, self.far = clipping_range
        self.batch_size = batch_size
        self.splats = [load_splat_ply(os.path.join(d, "exports", "splat.ply"), device) for d in splat_dirs]
        self.augmenters = None
        if augmentations:
            self.augmenters = [
                SplatAugmenter(augmentations, d, s["means3d"].shape[0], device) for d, s in zip(splat_dirs, self.splats)
            ]
        K = intrinsics if intrinsics is not None else viserdex_intrinsics(width, height)
        self.K = torch.tensor(K, dtype=torch.float32, device=device)
        # camera pose in the env frame
        self.cam_pos_e = torch.tensor(camera_pos, dtype=torch.float32, device=device)
        self.cam_quat_e = torch.tensor(camera_rot_ros, dtype=torch.float32, device=device)  # ROS convention
        T = torch.eye(4, device=device)
        T[:3, :3] = math_utils.matrix_from_quat(self.cam_quat_e)
        T[:3, 3] = self.cam_pos_e
        self.view_e = torch.linalg.inv(T)  # env -> camera

    def num_splats(self) -> list[int]:
        return [s["means3d"].shape[0] for s in self.splats]

    def view_matrices(self, obj_pos_e: torch.Tensor, obj_quat_e: torch.Tensor, obj_scale: torch.Tensor) -> torch.Tensor:
        """World(=object body frame, unscaled splat coords)-to-camera matrices ``V . T_obj . S``. Shape (B, 4, 4)."""
        B = obj_pos_e.shape[0]
        T = torch.eye(4, device=self.device).repeat(B, 1, 1)
        T[:, :3, :3] = math_utils.matrix_from_quat(obj_quat_e) * obj_scale.unsqueeze(1)  # R . diag(s)
        T[:, :3, 3] = obj_pos_e
        return self.view_e.unsqueeze(0) @ T

    @torch.no_grad()
    def render(
        self,
        obj_ids: torch.Tensor,
        obj_pos_e: torch.Tensor,
        obj_quat_e: torch.Tensor,
        obj_scale: torch.Tensor,
        augment: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render B cameras. Returns rgb (B, 3, H, W) float in [0, 1] and depth (B, 1, H, W) (0 = empty)."""
        B = obj_ids.shape[0]
        rgb = torch.zeros(B, 3, self.height, self.width, device=self.device)
        depth = torch.zeros(B, 1, self.height, self.width, device=self.device)
        if B == 0:
            return rgb, depth
        viewmats = self.view_matrices(obj_pos_e, obj_quat_e, obj_scale)
        for c, splat in enumerate(self.splats):
            idx_c = (obj_ids == c).nonzero(as_tuple=False).squeeze(-1)
            for idx in torch.split(idx_c, self.batch_size):
                n = idx.numel()
                if n == 0:
                    continue
                if augment and self.augmenters is not None:
                    col = self.augmenters[c]({"sh0": splat["sh0"], "shN": splat["shN"]}, n)
                    colors = torch.cat([col["sh0"], col["shN"]], dim=2)  # [n, N, 16, 3]
                else:
                    colors = torch.cat([splat["sh0"], splat["shN"]], dim=1)  # [N, 16, 3]
                img, _, _ = rasterization(
                    means=splat["means3d"],
                    quats=splat["quats"],
                    scales=splat["scales"],
                    opacities=splat["opacities"],
                    colors=colors,
                    viewmats=viewmats[idx],
                    Ks=self.K.expand(n, 3, 3),
                    width=self.width,
                    height=self.height,
                    sh_degree=3,
                    near_plane=self.near,
                    far_plane=self.far,
                    packed=True,
                    rasterize_mode="antialiased",  # [R]
                    render_mode="RGB+D",
                )  # [n, H, W, 4]
                rgb[idx] = img[..., :3].clamp(0.0, 1.0).permute(0, 3, 1, 2)
                depth[idx] = img[..., 3:4].permute(0, 3, 1, 2)
        return rgb, depth
