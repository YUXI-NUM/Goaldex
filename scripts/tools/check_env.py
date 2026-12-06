"""Sanity checks for the teacher env: observation dims vs. [G] Table 8, reward/termination activity, DR values.

    python scripts/tools/check_env.py --headless --num_envs 64 --steps 300
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="GoalDex-Teacher-Allegro-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.assets import OBJECT_NAMES  # noqa: E402
from goaldex.tasks.inhand.mdp.events import get_object_class_ids  # noqa: E402

EXPECTED = {"policy": 81, "critic_prop": 81, "goal": 11, "state": 110, "obj_class": 5}  # [G] Table 8 (sum 207)

cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
obs, _ = env.reset()
ok = True
for k, v in obs.items():
    exp = EXPECTED.get(k)
    flag = "OK" if exp == v.shape[-1] else f"MISMATCH (expected {exp})"
    ok &= exp == v.shape[-1]
    print(f"[obs] {k:12s} {tuple(v.shape)}  {flag}")
print("[obs] state term dims:", dict(zip(u.observation_manager.active_terms["state"],
                                         [d[0] for d in u.observation_manager.group_obs_term_dim["state"]])))
ids = get_object_class_ids(u)
print("[objects] envs per class:", {OBJECT_NAMES[i]: int((ids == i).sum()) for i in range(len(OBJECT_NAMES))})
scales = u.event_manager.get_term_cfg("object_scale").func.scales
print(f"[objects] scale factor min {scales.min():.3f} max {scales.max():.3f} mean {scales.mean():.3f}")
mass = obs["state"][:, 16:17]
print(f"[objects] mass [kg] per class:",
      {OBJECT_NAMES[i]: round(float(mass[ids == i].mean()), 4) for i in range(len(OBJECT_NAMES))})

reward_sums = {n: 0.0 for n in u.reward_manager.active_terms}
term_counts = {n: 0 for n in u.termination_manager.active_terms}
cs_max = 0.0
for t in range(args.steps):
    actions = 2.0 * torch.rand(u.num_envs, u.action_manager.total_action_dim, device=u.device) - 1.0
    obs, rew, terminated, truncated, extras = env.step(actions)
    for n in reward_sums:
        reward_sums[n] += float(u.reward_manager._step_reward[:, u.reward_manager.active_terms.index(n)].mean())
    for n in term_counts:
        # mask with this step's dones: on Isaac Lab 2.3.0 get_term() keeps the last episode's value after a reset
        term_counts[n] += int((u.termination_manager.get_term(n) & (terminated | truncated)).sum())
    cs_max = max(cs_max, float(u.command_manager.get_term("object_pose").metrics["consecutive_success"].max()))
    for k, v in obs.items():
        if not torch.isfinite(v).all():
            print(f"[ERROR] non-finite values in obs group {k} at step {t}")
            ok = False
print("[reward] mean per-step contribution (weighted, x dt):", {k: round(v / args.steps, 5) for k, v in reward_sums.items()})
print("[term] counts over rollout:", term_counts)
print(f"[cmd] max consecutive successes under random actions: {cs_max}")
names = u.observation_manager.active_terms["state"]
dims = [d[0] for d in u.observation_manager.group_obs_term_dim["state"]]
for name, chunk in zip(names, torch.split(obs["state"], dims, dim=-1)):
    print(f"[state] {name:18s} min {chunk.min().item():+9.4f} max {chunk.max().item():+9.4f} |mean| {chunk.abs().mean().item():.4f}")
for name, chunk in zip(u.observation_manager.active_terms["policy"],
                       torch.split(obs["policy"], [d[0] for d in u.observation_manager.group_obs_term_dim["policy"]], -1)):
    print(f"[prop]  {name:18s} min {chunk.min().item():+9.4f} max {chunk.max().item():+9.4f}")
print("CHECK PASSED" if ok else "CHECK FAILED")
sys.stdout.flush()
env.close()
app.close()
