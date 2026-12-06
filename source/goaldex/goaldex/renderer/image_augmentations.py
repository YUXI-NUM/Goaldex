"""Post-rasterization image transforms.

Ported from ViserDex ``pose_estimator/transforms.py`` (Copyright (c) 2026 ETH Zurich (RSL), BSD-3-Clause).

* ``binary_opening`` — [R] applies it to every 3DGS image after hand masking (``transform_names`` default) to
  remove thin fragments left at the hand silhouette.
* ``iso`` + ``motion_blur`` — the image augmentations [R] uses for 3DGS-trained pose estimators (``GS_ONLY_AUGS``).
  ASSUMPTION: [G] does not list image-space augmentations for the student; we reuse these two.

All functions take float images in [0, 1] with shape (B, 3, H, W). As in [R], the apply/skip decision of each
transform is drawn once per call (shared by the batch), while blur kernel sizes/angles are per image.
"""

from __future__ import annotations

import torch
import kornia.filters as KF
import kornia.morphology as KM


def binary_opening(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    kernel = torch.ones(kernel_size, kernel_size, device=x.device)
    opened = KM.opening((x.sum(dim=1, keepdim=True) > 0).float(), kernel)
    return x * opened


def iso_like_noise(x: torch.Tensor, p: float = 0.25, color_shift: float = 0.05, intensity: float = 0.5) -> torch.Tensor:
    if torch.rand(1).item() > p:
        return x
    shot = torch.clamp(torch.poisson(x * 255.0) / 255.0, 0.0, 1.0)
    noisy = (shot + torch.randn_like(x) * intensity) * color_shift
    noisy = noisy + torch.randn(x.size(0), x.size(1), 1, 1, device=x.device) * color_shift
    # NOTE: [R] returns x + clamp(noisy, 0, 1) without a final clamp; we clamp to keep a valid uint8 image.
    return torch.clamp(x + torch.clamp(noisy, 0.0, 1.0), 0.0, 1.0)


def random_motion_blur(x: torch.Tensor, p: float = 0.5, blur_limit: tuple[int, int] = (3, 17)) -> torch.Tensor:
    if torch.rand(1).item() > p:
        return x
    B = x.shape[0]
    ks = torch.randint(blur_limit[0] // 2, blur_limit[1] // 2 + 1, (B,), device=x.device) * 2 + 1
    out = x.clone()
    for k in torch.unique(ks).tolist():
        idx = (ks == k).nonzero(as_tuple=False).squeeze(1)
        # [R]: angle ~ U(-1, 1) (degrees in kornia), direction ~ U(0, 1)
        angle = torch.rand(len(idx), device=x.device) * 2.0 - 1.0
        direction = torch.rand(len(idx), device=x.device)
        out[idx] = KF.motion_blur(x[idx], kernel_size=int(k), angle=angle, direction=direction).to(x.dtype)
    return out


def augment_images(x: torch.Tensor, iso: bool = True, motion_blur: bool = True) -> torch.Tensor:
    if iso:
        x = iso_like_noise(x)
    if motion_blur:
        x = random_motion_blur(x)
    return x
