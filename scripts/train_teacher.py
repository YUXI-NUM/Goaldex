"""Train the privileged GoalDex teacher with RSL-RL PPO.

Example (paper scale, [G] Table 9):
    python scripts/train_teacher.py --headless
Multi-GPU (rsl_rl data-parallel; --num_envs is per GPU):
    torchrun --nnodes=1 --nproc_per_node=2 scripts/train_teacher.py --headless --distributed --num_envs 12288
Local smoke test (small GPU):
    python scripts/train_teacher.py --headless --num_envs 512 --max_iterations 10
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train the GoalDex privileged teacher.")
parser.add_argument("--task", type=str, default="GoalDex-Teacher-Allegro-v0")
parser.add_argument("--num_envs", type=int, default=None, help="Override number of envs (paper: 24576).")
parser.add_argument("--num_mini_batches", type=int, default=None, help="Override PPO mini-batches (paper: 12).")
parser.add_argument("--max_iterations", type=int, default=None, help="Total iterations (also counted on resume).")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb", "neptune"])
parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint (model_*.pt) to resume from.")
parser.add_argument("--resume_lr", type=float, default=None,
                    help="Learning rate to resume with (default: the one stored in the checkpoint).")
parser.add_argument("--save_interval",type=int, default=None, help="Checkpoint every N iterations (cfg default 200).")
parser.add_argument("--distributed", action="store_true", help="Multi-GPU: one process per GPU (launch with torchrun).")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.learning import register_rsl_rl_classes  # noqa: E402
from goaldex.utils import PhysXError, PhysXErrorGuard  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    register_rsl_rl_classes()
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.num_mini_batches is not None:
        agent_cfg.algorithm.num_mini_batches = args_cli.num_mini_batches
    if args_cli.save_interval is not None:
        agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.logger = args_cli.logger
    agent_cfg.run_name = args_cli.run_name
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device
    if args_cli.distributed:  # one process per GPU (same recipe as Isaac Lab's rsl_rl train.py)
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.seed = agent_cfg.seed + app_launcher.local_rank
    env_cfg.seed = agent_cfg.seed

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.join(log_root, run_dir)
    print(f"[INFO] Logging to {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)

    # Store the performance-curriculum state in every checkpoint so a resumed run continues where it stopped.
    cm = env.unwrapped.curriculum_manager
    curr = None
    if "performance" in cm.active_terms:
        curr = cm._term_cfgs[cm.active_terms.index("performance")].func
    save = runner.save

    def save_with_curriculum(path, infos=None):
        infos = dict(infos or {})
        if curr is not None:
            infos["curriculum"] = curr.state_dict()
        # rsl_rl does not store the adaptive learning rate; without it a resumed run restarts at 1e-3, and with the
        # 1024x4 actor that first step reaches KL ~20 (measured, scripts/tools/diag_teacher_kl.py)
        infos["learning_rate"] = runner.alg.learning_rate
        return save(path, infos=infos)

    runner.save = save_with_curriculum
    if args_cli.resume:
        print(f"[INFO] Resuming from {args_cli.resume}")
        infos = runner.load(args_cli.resume)
        if curr is not None and infos and "curriculum" in infos:
            curr.load_state_dict(infos["curriculum"])
            print(f"[INFO] Restored curriculum state {infos['curriculum']}")
        elif curr is not None:
            print("[WARN] Checkpoint has no curriculum state; the curriculum restarts from progress 0.")
        lr = args_cli.resume_lr if args_cli.resume_lr is not None else (infos or {}).get("learning_rate")
        if lr is not None:
            runner.alg.learning_rate = lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = lr
            print(f"[INFO] Restored learning rate {lr:.3g}")
        else:
            print("[WARN] Checkpoint has no learning rate; restarting the adaptive schedule at "
                  f"{runner.alg.learning_rate:.3g} (pass --resume_lr to override).")

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # Give PyTorch's cached blocks back after every PPO update so PhysX can grow its GPU heap
    # (on 8 GB GPUs PhysX OOM'd mid-run while torch held cache), and abort on any PhysX error.
    update = runner.alg.update

    def update_and_release(*a, **kw):
        out = update(*a, **kw)
        torch.cuda.empty_cache()
        return out

    runner.alg.update = update_and_release
    guard = PhysXErrorGuard().install()
    guard.wrap_step(env)
    try:
        remaining = agent_cfg.max_iterations - runner.current_learning_iteration
        runner.learn(num_learning_iterations=max(remaining, 0), init_at_random_ep_len=True)
    except PhysXError as e:
        # The policy has not been updated with the corrupted rollout yet -> still valid.
        it = runner.current_learning_iteration
        path = os.path.join(log_dir, f"model_{it}_physx_abort.pt")
        runner.save(path)
        print(f"[ERROR] {e}\n[ERROR] Aborted at iteration {it}; saved last valid policy to {path}. "
              "Resume with --resume and fewer envs.")
        sys.stdout.flush()
        os._exit(2)  # Kit cannot shut down cleanly after a PhysX GPU failure
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
