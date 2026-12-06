"""Evaluate a trained teacher following the simulation protocol of [G] Sec. 4.

Protocol: 64 envs, two evaluation episodes per env, (run per seed with --seed). Success threshold 0.4 rad
([G] Sec. 4; the teacher has no success-prediction head, so a goal counts when the true error is below the
threshold). Reports consecutive successes (CS = goals reached in an episode before it ends by drop / timeout of
the 10 s success window) and time-to-success (TTS), overall and per object.

    python scripts/eval_teacher.py --headless --checkpoint logs/rsl_rl/goaldex_teacher/<run>/model_XXXX.pt
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate the GoalDex privileged teacher.")
parser.add_argument("--task", type=str, default="GoalDex-Teacher-Allegro-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes_per_env", type=int, default=2)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--success_threshold", type=float, default=0.4)
parser.add_argument("--max_steps", type=int, default=200_000, help="Safety cap on simulation steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.assets import OBJECT_NAMES  # noqa: E402
from goaldex.learning import register_rsl_rl_classes  # noqa: E402
from goaldex.tasks.inhand.mdp.events import get_object_class_ids  # noqa: E402


def main():
    register_rsl_rl_classes()
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    env_cfg.commands.object_pose.success_threshold = args_cli.success_threshold
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device or agent_cfg.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    base_env = env.unwrapped
    env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=base_env.device)

    cmd = base_env.command_manager.get_term("object_pose")
    class_ids = get_object_class_ids(base_env)
    n = base_env.num_envs
    episodes_done = torch.zeros(n, dtype=torch.long, device=base_env.device)
    ep_cs: list[tuple[int, float, str]] = []  # (class id, CS, termination reason)
    tts_sum = torch.zeros(n, device=base_env.device)
    tts_cnt = torch.zeros(n, device=base_env.device)

    obs = env.get_observations()
    for step in range(args_cli.max_steps):
        cs_before = cmd.metrics["consecutive_success"].clone()
        tts_sum_before, tts_cnt_before = cmd.tts_sum.clone(), cmd.tts_count.clone()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
        active = episodes_done < args_cli.episodes_per_env
        # time-to-success of goals reached by envs that are still being evaluated
        tts_sum += torch.where(active, cmd.tts_sum - tts_sum_before, torch.zeros_like(tts_sum))
        tts_cnt += torch.where(active, cmd.tts_count - tts_cnt_before, torch.zeros_like(tts_cnt))
        done_ids = (dones.bool() & active).nonzero(as_tuple=False).squeeze(-1)
        tm = base_env.termination_manager
        for i in done_ids.tolist():
            reason = next((k for k in tm.active_terms if bool(tm.get_term(k)[i])), "unknown")
            ep_cs.append((int(class_ids[i]), float(cs_before[i]), reason))
        episodes_done[done_ids] += 1
        if bool((episodes_done >= args_cli.episodes_per_env).all()):
            break
        if step % 3000 == 0:
            print(f"[step {step}] finished episodes: {int(episodes_done.sum())}/{n * args_cli.episodes_per_env}")

    cs_all = torch.tensor([c for _, c, _ in ep_cs])
    result = {
        "checkpoint": args_cli.checkpoint,
        "seed": args_cli.seed,
        "success_threshold": args_cli.success_threshold,
        "num_episodes": len(ep_cs),
        "consecutive_successes_mean": cs_all.mean().item() if len(ep_cs) else float("nan"),
        "consecutive_successes_std": cs_all.std().item() if len(ep_cs) > 1 else float("nan"),  # across episodes
        "consecutive_successes_median": cs_all.median().item() if len(ep_cs) else float("nan"),
        "time_to_success_mean_s": (tts_sum.sum() / tts_cnt.sum().clamp(min=1)).item(),
        "termination_reasons": {r: sum(1 for *_, x in ep_cs if x == r) for r in {x for *_, x in ep_cs}},
        "per_object": {},
    }
    for k, name in enumerate(OBJECT_NAMES):
        cs_k = [c for cid, c, _ in ep_cs if cid == k]
        mask = class_ids == k
        result["per_object"][name] = {
            "episodes": len(cs_k),
            "consecutive_successes_mean": sum(cs_k) / max(len(cs_k), 1),
            "time_to_success_mean_s": (tts_sum[mask].sum() / tts_cnt[mask].sum().clamp(min=1)).item(),
        }
    print(json.dumps(result, indent=2))
    stem = os.path.splitext(os.path.basename(args_cli.checkpoint))[0]  # one file per checkpoint and seed
    out = os.path.join(os.path.dirname(args_cli.checkpoint), f"eval_{stem}_seed{args_cli.seed}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[INFO] Saved results to {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
