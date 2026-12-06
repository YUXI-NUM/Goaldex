"""Multi-object spawning with an explicit object-class tag per env.

GoalDex trains one policy over 5 objects and gives the teacher a one-hot object identity O_class ([G] Sec. 3.2).
Isaac Lab's :func:`spawn_multi_asset` (random_choice=False) assigns ``assets_cfg[index % N]`` to the ``index``-th
matched prim path; we recompute the same ordering and write the class index as a custom USD attribute so it can be
read back robustly (see :func:`events.get_object_class_ids`).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.wrappers import wrappers
from isaaclab.sim.spawners.wrappers.wrappers_cfg import MultiAssetSpawnerCfg
try:  # Isaac Lab >= 2.3.1
    from isaaclab.sim.utils.stage import get_current_stage
except ImportError:  # Isaac Lab 2.3.0 (isaaclab ext 0.47.x, the server's regrind env)
    from isaacsim.core.utils.stage import get_current_stage
from isaaclab.utils import configclass
from pxr import Sdf

from .events import OBJECT_CLASS_ATTR


def spawn_tagged_multi_asset(prim_path: str, cfg: "TaggedMultiAssetSpawnerCfg", *args, **kwargs):
    if cfg.random_choice:
        raise ValueError("TaggedMultiAssetSpawnerCfg requires random_choice=False (deterministic class assignment).")
    prim = wrappers.spawn_multi_asset(prim_path, cfg, *args, **kwargs)
    root_path, asset_path = prim_path.rsplit("/", 1)
    source_prim_paths = sim_utils.find_matching_prim_paths(root_path)
    stage = get_current_stage()
    n = len(cfg.assets_cfg)
    for index, source in enumerate(source_prim_paths):
        p = stage.GetPrimAtPath(f"{source}/{asset_path}")
        p.CreateAttribute(OBJECT_CLASS_ATTR, Sdf.ValueTypeNames.Int, custom=True).Set(index % n)
    return prim


@configclass
class TaggedMultiAssetSpawnerCfg(MultiAssetSpawnerCfg):
    func = spawn_tagged_multi_asset
    random_choice: bool = False
