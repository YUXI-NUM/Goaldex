"""Hand-occlusion masking for object-only 3DGS renders ([V] Sec. III-C2, used by [G] Sec. 3.4).

Ported from ViserDex ``tasks/manipulation/inhand/mdp/masking.py`` (Copyright (c) 2026 ETH Zurich (RSL), BSD-3).
[R] does not ray-cast the hand online: ``masking_data.pt`` stores, for every finger chain and every discretised
joint configuration, the image pixels covered by each link together with the link depth, pre-computed for the
calibrated camera. A splat pixel is blacked out where ``D_hand <= D_splat``.

The table is large (2.7 GB on disk), so it can live on the CPU (``storage_device="cpu"``); the per-step lookups
are index gathers whose results are moved to the render device.
"""

from __future__ import annotations

import torch


class DiscretizedJointPositionsMasker:
    def __init__(self, data_path: str, joint_names: list[str], device: str, storage_device: str = "cpu"):
        self.device = device
        self.storage_device = storage_device
        data = torch.load(data_path, weights_only=False, map_location=storage_device)
        # resolve joint ids of each chain in the order of the articulation's joint list
        self.chain_joint_ids = []
        for names in data["joint_names"]:
            # [R] uses Articulation.find_joints(names) (preserve_order=False) -> articulation order
            ids = sorted(joint_names.index(n) for n in names)
            self.chain_joint_ids.append(torch.tensor(ids, dtype=torch.long, device=device))
        self.bin_data = data["bin_data"]
        self.bin_size = [torch.as_tensor(b, device=device) for b in data["bin_size"]]
        self.min_bin = [torch.as_tensor(b, device=device) for b in data["min_bin"]]
        self.max_bin = [torch.as_tensor(b, device=device) for b in data["max_bin"]]

    def hand_depth(self, joint_pos: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Per-pixel depth of the closest hand link, +inf where the hand is absent. Shape (B, 1, H, W)."""
        B = joint_pos.shape[0]
        mask = torch.full((B, height, width), torch.inf, device=self.device)
        for chain, joint_ids in enumerate(self.chain_joint_ids):
            q = joint_pos[:, joint_ids]
            bins = torch.floor(q / self.bin_size[chain]).int()
            lo, hi = self.min_bin[chain].unsqueeze(0), self.max_bin[chain].unsqueeze(0)
            ids = (torch.clamp(bins, min=lo, max=hi) - lo).long()
            for i in range(ids.shape[-1]):
                # link i of the chain depends on joints 0..i
                index = tuple(ids[:, : i + 1].T.to(self.storage_device))
                pixels = self.bin_data[chain][i][index].to(self.device)  # (B, P, 3): row, col, depth
                mask = self._update(pixels, mask)
        return mask.unsqueeze(1)

    @staticmethod
    def _update(pixels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        new = torch.full_like(mask, torch.inf)
        i = pixels[:, :, 0].long()
        j = pixels[:, :, 1].long()
        n = torch.arange(i.shape[0], device=pixels.device).view(-1, 1).expand_as(i)
        new[n, i, j] = pixels[:, :, 2].float()
        return torch.minimum(mask, new)

    def apply(self, rgb: torch.Tensor, depth: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """Zero out object pixels hidden behind the hand ([R] ``apply_masks``). rgb/depth: (B, C, H, W)."""
        hand = self.hand_depth(joint_pos, rgb.shape[-2], rgb.shape[-1])
        occluded = hand <= depth
        return rgb.masked_fill(occluded.expand_as(rgb), 0.0)
