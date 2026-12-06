"""Pre-rasterization 3DGS augmentations ([V] Sec. III-B, Table I; used by [G] App. B.2).

Ported from ViserDex ``viserdex/renderer/augmentations/{augmentations,default_augmentations}.py``
(Copyright (c) 2026 ETH Zurich (RSL), BSD-3-Clause). Parameters of ``DEFAULT_AUGMENTATIONS`` are copied verbatim.

Difference to the original: [R] renders cameras in batches of 128 and draws ONE augmented splat per batch (all
128 cameras share every random decision). Here every *camera* (env) draws its own sample, including the
apply/skip coin flips, because our batches are small and a shared sample would make whole mini-batches
identical. This is an implementation choice, not something either paper specifies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

# --------------------------------------------------------------------------------------------------------------
# Noise primitives (same semantics as isaaclab.utils.noise.UniformNoiseCfg with operation add/scale/abs)
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Uniform:
    n_min: float
    n_max: float
    operation: str = "add"  # "add" | "scale" | "abs"

    def sample(self, shape, device) -> torch.Tensor:
        return torch.rand(shape, device=device) * (self.n_max - self.n_min) + self.n_min

    def apply(self, data: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if self.operation == "add":
            return data + noise
        if self.operation == "scale":
            return data * noise
        if self.operation == "abs":
            return noise.expand_as(data)
        raise ValueError(self.operation)


# --------------------------------------------------------------------------------------------------------------
# Augmentation configs
# --------------------------------------------------------------------------------------------------------------


@dataclass
class NoiseAug:
    """Independent noise per splat element ([V] Table I "Random Noise")."""

    keys: list[str]
    noise: Uniform
    probability: float = 1.0


@dataclass
class ClusteredNoiseAug:
    """Same noise for all splats of a cluster ([V] Table I "Spatial / Color Cluster"); ``cluster_file=None`` means a
    single cluster containing every splat ([V] "Global")."""

    keys: list[str]
    noise: Uniform
    cluster_file: str | None
    cluster_fraction: float
    probability: float = 1.0
    noise_per_cluster: bool = True


@dataclass
class ShiftAug:
    """One scalar shift/scale per camera ([V] Table I "Global Shift")."""

    keys: list[str]
    noise: Uniform
    probability: float = 1.0
    apply_per_key: bool = True


_CL = "exports/clusters/indices"
DEFAULT_AUGMENTATIONS: list = [
    # Basic noise
    NoiseAug(["sh0"], Uniform(-0.1, 0.1), 0.2),
    NoiseAug(["shN"], Uniform(-0.1, 0.1), 0.2),
    NoiseAug(["sh0"], Uniform(0.8, 1.2, "scale"), 0.2),
    NoiseAug(["shN"], Uniform(0.8, 1.2, "scale"), 0.2),
    # Spatial (means3d) clusters
    ClusteredNoiseAug(["sh0", "shN"], Uniform(-0.1, 0.1), f"{_CL}/splat_clustered_means3d_indices.pt", 0.1, 0.8),
    ClusteredNoiseAug(["sh0", "shN"], Uniform(0.9, 1.1, "scale"), f"{_CL}/splat_clustered_means3d_indices.pt", 0.2, 0.8),
    # Color (sh0) clusters
    ClusteredNoiseAug(["sh0"], Uniform(-0.2, 0.2), f"{_CL}/splat_clustered_sh0_indices.pt", 0.1, 0.8),
    ClusteredNoiseAug(["shN"], Uniform(-0.1, 0.1), f"{_CL}/splat_clustered_sh0_indices.pt", 0.1, 0.8),
    ClusteredNoiseAug(["sh0", "shN"], Uniform(0.6, 1.4, "scale"), f"{_CL}/splat_clustered_sh0_indices.pt", 0.1, 0.8),
    # Global
    ClusteredNoiseAug(["sh0", "shN"], Uniform(0.6, 1.4, "scale"), None, 1.0, 0.2),
    ClusteredNoiseAug(["shN"], Uniform(-0.1, 0.1), None, 1.0, 0.2),
    ShiftAug(["sh0", "shN"], Uniform(-0.2, 0.2), 0.8, apply_per_key=False),
    ShiftAug(["sh0"], Uniform(0.9, 1.4, "scale"), 0.8, apply_per_key=False),
]


# --------------------------------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------------------------------


class SplatAugmenter:
    """Applies a list of augmentations to the colour coefficients of ONE object's splat for B cameras.

    ``__call__(colors={"sh0": [N,1,3], "shN": [N,15,3]}, B)`` returns per-camera tensors ``[B,N,1,3]`` / ``[B,N,15,3]``.
    """

    def __init__(self, augs: list, splat_dir: str, num_splats: int, device: str):
        self.augs = augs
        self.device = device
        self._clusters: list[torch.Tensor | None] = []
        for aug in augs:
            if isinstance(aug, ClusteredNoiseAug) and aug.cluster_file is not None:
                idx = torch.load(os.path.join(splat_dir, aug.cluster_file), map_location=device).long().flatten()
                if idx.numel() != num_splats:
                    raise ValueError(f"cluster file {aug.cluster_file} has {idx.numel()} entries, splat has {num_splats}")
                # remap to contiguous ids
                _, idx = torch.unique(idx, return_inverse=True)
                self._clusters.append(idx)
            elif isinstance(aug, ClusteredNoiseAug):
                self._clusters.append(torch.zeros(num_splats, dtype=torch.long, device=device))
            else:
                self._clusters.append(None)

    def _gate(self, B: int, p: float) -> torch.Tensor:
        return torch.rand(B, device=self.device) < p  # per-camera apply/skip

    def __call__(self, colors: dict[str, torch.Tensor], B: int) -> dict[str, torch.Tensor]:
        out = {k: v.unsqueeze(0).expand(B, *v.shape).clone() for k, v in colors.items()}
        for aug, clusters in zip(self.augs, self._clusters):
            if isinstance(aug, NoiseAug):
                for k in aug.keys:
                    g = self._gate(B, aug.probability).view(B, 1, 1, 1)
                    noisy = aug.noise.apply(out[k], aug.noise.sample(out[k].shape, self.device))
                    out[k] = torch.where(g, noisy, out[k])
            elif isinstance(aug, ClusteredNoiseAug):
                n_cl = int(clusters.max()) + 1
                sel = torch.rand(B, n_cl, device=self.device) < aug.cluster_fraction  # [B, C]
                sel = sel[:, clusters].view(B, -1, 1, 1)  # [B, N, 1, 1]
                for k in aug.keys:
                    g = self._gate(B, aug.probability).view(B, 1, 1, 1)
                    x = out[k]
                    if aug.noise_per_cluster:
                        n = aug.noise.sample((B, n_cl, *x.shape[2:]), self.device)
                        noisy = aug.noise.apply(x, n[:, clusters])
                    else:
                        noisy = aug.noise.apply(x, aug.noise.sample(x.shape, self.device))
                    out[k] = torch.where(g & sel, noisy, x)
            elif isinstance(aug, ShiftAug):
                if aug.apply_per_key:
                    for k in aug.keys:
                        g = self._gate(B, aug.probability).view(B, 1, 1, 1)
                        n = aug.noise.sample((B, 1, 1, 1), self.device)
                        out[k] = torch.where(g, aug.noise.apply(out[k], n), out[k])
                else:  # one shared scalar per camera across all keys ([R] apply_per_key=False)
                    g = self._gate(B, aug.probability).view(B, 1, 1, 1)
                    n = aug.noise.sample((B, 1, 1, 1), self.device)
                    for k in aug.keys:
                        out[k] = torch.where(g, aug.noise.apply(out[k], n), out[k])
        return out

