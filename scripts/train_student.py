"""Distil the privileged teacher into the visual student with online DAgger ([G] App. B.3).

Paper scale ([G] Table 11; needs a large GPU):
    python scripts/train_student.py --headless --teacher logs/rsl_rl/goaldex_teacher/<run>/model_<it>.pt
Paper setup, 2 GPUs x 320 envs ([G] App. B.3; --num_envs is per GPU):
    torchrun --nnodes=1 --nproc_per_node=2 scripts/train_student.py --headless --distributed --num_envs 320 --teacher <ckpt>
Small GPU (8 GB) pipeline run:
    python scripts/train_student.py --headless --teacher <ckpt> --num_envs 16 --num_mini_batches 8 --grad_checkpoint
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train the GoalDex visual student (online DAgger).")
parser.add_argument("--task", type=str, default="GoalDex-Student-Allegro-v0")
parser.add_argument("--teacher", type=str, required=True, help="Teacher checkpoint (rsl_rl model_*.pt).")
parser.add_argument("--num_envs", type=int, default=None, help="Paper: 640.")
parser.add_argument("--num_mini_batches", type=int, default=None, help="Paper: 32.")
parser.add_argument("--num_steps_per_env", type=int, default=None, help="Paper: 45.")
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--save_interval", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--resume", type=str, default=None, help="Student checkpoint to resume from.")
parser.add_argument("--grad_checkpoint", action="store_true", help="Activation checkpointing in the ResNets.")
parser.add_argument("--no_amp", action="store_true")
parser.add_argument("--masking_device", type=str, default=None, help="Where to keep the 2.7 GB hand-mask table.")
parser.add_argument("--render_batch_size", type=int, default=None)
parser.add_argument("--distributed", action="store_true", help="Multi-GPU: one process per GPU (launch with torchrun).")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.learning.online_dagger import StudentDAggerRunner  # noqa: E402
from goaldex.utils import PhysXError, PhysXErrorGuard  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg = load_cfg_from_registry(args_cli.task, "student_cfg_entry_point")
    cfg.teacher_checkpoint = os.path.abspath(args_cli.teacher)
    for name in ("num_mini_batches", "num_steps_per_env", "max_iterations", "save_interval", "seed"):
        if getattr(args_cli, name) is not None:
            setattr(cfg, name, getattr(args_cli, name))
    cfg.run_name = args_cli.run_name
    if args_cli.grad_checkpoint:
        cfg.policy.grad_checkpoint = True
    if args_cli.no_amp:
        cfg.amp = False
    if args_cli.device is not None:
        cfg.device = args_cli.device
    if args_cli.distributed:  # one process per GPU
        cfg.device = f"cuda:{app_launcher.local_rank}"
        env_cfg.sim.device = cfg.device
        cfg.seed = cfg.seed + app_launcher.local_rank
    img_params = env_cfg.observations.images.rgb.params
    if args_cli.masking_device is not None:
        img_params["masking_storage_device"] = args_cli.masking_device
    if args_cli.render_batch_size is not None:
        img_params["render_batch_size"] = args_cli.render_batch_size
    env_cfg.seed = cfg.seed
    teacher_agent_cfg = load_cfg_from_registry(cfg.teacher_task, "rsl_rl_cfg_entry_point")

    log_root = os.path.abspath(os.path.join("logs", "student", cfg.experiment_name))
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{cfg.run_name}" if cfg.run_name else "")
    log_dir = os.path.join(log_root, run_dir)
    if int(os.getenv("RANK", "0")) == 0:
        os.makedirs(log_dir, exist_ok=True)
        print(f"[INFO] Logging to {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    guard = PhysXErrorGuard().install()
    guard.wrap_step(env)
    runner = StudentDAggerRunner(env, cfg, teacher_agent_cfg, log_dir, cfg.device)
    if args_cli.resume:
        runner.load(args_cli.resume)
        print(f"[INFO] Resumed from {args_cli.resume} (iter {runner.it}, beta {runner.beta:.4f})")
    if runner.log_dir:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "student.yaml"), cfg)
    n_params = sum(p.numel() for p in runner.policy.parameters())
    print(f"[INFO] student parameters: {n_params / 1e6:.1f} M; envs {env.num_envs}; mini-batch "
          f"{max(env.num_envs // cfg.num_mini_batches, 1)} env-sequences x {cfg.num_steps_per_env} steps")
    try:
        runner.learn(cfg.max_iterations - runner.it)
    except PhysXError as e:
        path = os.path.join(log_dir, f"model_{runner.it}_physx_abort_rank{runner.rank}.pt")
        os.makedirs(log_dir, exist_ok=True)
        runner.save(path)
        print(f"[ERROR] {e}\n[ERROR] Aborted at iteration {runner.it}; saved {path}.")
        sys.stdout.flush()
        os._exit(2)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
