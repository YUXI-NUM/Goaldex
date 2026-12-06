"""Sanity checks for the student's 3DGS observations.

  * splat <-> physics geometry alignment per object (extent and centre of the splat vs. the USD collision/visual
    bound, both in the object frame, including the per-env scale),
  * image grid (raw render | masked+augmented current image | goal image) written to outputs/render_check/,
  * render timing and GPU memory.

    python scripts/tools/render_check.py --headless --num_envs 10 --steps 30
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="GoalDex-Student-Allegro-v0")
parser.add_argument("--num_envs", type=int, default=10)
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--out", type=str, default="outputs/render_check")
parser.add_argument("--masking_device", type=str, default="cpu")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.assets import OBJECT_NAMES  # noqa: E402
from goaldex.tasks.inhand.mdp.events import get_object_class_ids  # noqa: E402

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
cfg.observations.images.rgb.params["masking_storage_device"] = args.masking_device
t0 = time.time()
env = gym.make(args.task, cfg=cfg).unwrapped
print(f"[init] env created in {time.time() - t0:.1f}s; GPU mem {torch.cuda.memory_allocated() / 1e9:.2f} GB")
obs, _ = env.reset()
term = env.observation_manager._group_obs_class_term_cfgs["images"][0].func
ids = get_object_class_ids(env)
scales = term.scale_term.scales

# ---- 1. alignment: splat centre/extent vs USD bound in the object frame ----
stage = sim_utils.get_current_stage() if hasattr(sim_utils, "get_current_stage") else None
if stage is None:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
print("\n[align] object-frame extent (x,y,z) [mm] and centre offset [mm]; splat = 2-98 pct of Gaussian means")
seen = set()
for e in range(env.num_envs):
    c = int(ids[e])
    if c in seen:
        continue
    seen.add(c)
    prim = stage.GetPrimAtPath(f"/World/envs/env_{e}/object")
    rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    xf = UsdGeom.Xformable(prim)
    s_usd = np.ones(3)
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            s_usd = np.array(op.Get(), dtype=float)
    lo, hi = np.array(rng.GetMin()) * s_usd, np.array(rng.GetMax()) * s_usd
    m = term.renderer.splats[c]["means3d"].cpu().numpy()
    q = np.percentile(m, [2, 98], axis=0) * scales[e].cpu().numpy()
    usd_ext, spl_ext = (hi - lo) * 1000, (q[1] - q[0]) * 1000
    usd_ctr, spl_ctr = (hi + lo) / 2 * 1000, (q[1] + q[0]) / 2 * 1000
    print(f"  {OBJECT_NAMES[c]:13s} env{e:<3d} usd_scale {np.round(s_usd, 3)}  rel_scale {np.round(scales[e].cpu().numpy(), 3)}\n"
          f"      USD ext {np.round(usd_ext, 1)}  splat ext {np.round(spl_ext, 1)}  ratio {np.round(spl_ext / usd_ext, 3)}\n"
          f"      USD ctr {np.round(usd_ctr, 1)}  splat ctr {np.round(spl_ctr, 1)}  "
          f"#gaussians {m.shape[0]}")

# ---- 2. step and time the renders ----
actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(args.steps):
    obs, *_ = env.step(actions)
torch.cuda.synchronize()
dt = (time.time() - t0) / args.steps
all_ids = torch.arange(env.num_envs, device=env.device)
torch.cuda.synchronize()
t1 = time.time()
for _ in range(10):
    term.render_current(all_ids, augment=True)
torch.cuda.synchronize()
dr = (time.time() - t1) / 10
print(f"\n[time] env.step (incl. render) {dt * 1000:.1f} ms; render_current alone {dr * 1000:.1f} ms "
      f"for {env.num_envs} envs; peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

# ---- 3. image grid ----
raw, depth = term.renderer.render(ids, env.scene["object"].data.root_pos_w - env.scene.env_origins,
                                  env.scene["object"].data.root_quat_w, scales, augment=False)
hand = term.masker.hand_depth(env.scene["robot"].data.joint_pos, raw.shape[-2], raw.shape[-1])
occl = (hand <= depth) & (depth > 0)
img = obs["images"]["rgb"]
print(f"[mask] occluded fraction of object pixels per env: "
      f"{np.round((occl.sum((1, 2, 3)) / (depth > 0).sum((1, 2, 3)).clamp(min=1)).cpu().numpy(), 3)}")
print(f"[img] object pixel fraction current {np.round((img[:, 0].sum(1) > 0).float().mean((1, 2)).cpu().numpy(), 3)}")
print(f"[img] object pixel fraction goal    {np.round((img[:, 1].sum(1) > 0).float().mean((1, 2)).cpu().numpy(), 3)}")
rows = []
for e in range(env.num_envs):
    r = (raw[e].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    m = np.repeat((occl[e, 0].cpu().numpy() * 255).astype(np.uint8)[..., None], 3, -1)
    cur = img[e, 0].permute(1, 2, 0).cpu().numpy()
    goal = img[e, 1].permute(1, 2, 0).cpu().numpy()
    rows.append(np.concatenate([r, m, cur, goal], axis=1))
os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, "grid.png")
Image.fromarray(np.concatenate(rows, axis=0)).resize((4 * 240, env.num_envs * 240), Image.NEAREST).save(path)
print(f"[img] columns: raw render | hand occlusion mask | student current image | goal image -> {path}")
print("RENDER CHECK DONE")
sys.stdout.flush()
env.close()
app.close()
