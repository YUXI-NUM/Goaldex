"""Evaluate the visual student ([G] Sec. 4).

--mode policy (default): the student acts (mean action, ASSUMPTION). A goal counts as reached when the student's
    completion head predicts d^_theta(q^_rel) < thr for ``--consecutive`` (=3) steps AND the true error < thr
    (0.4 rad). Predicted completion with true error >= thr is a *prediction failure*: the goal is discarded and
    resampled without credit. Reported: CS, TTS, prediction-failure rate, per-step F1 of the completion
    prediction (single-step label d^ < thr vs. true error < thr; ASSUMPTION), per-object breakdown.
--mode recon: the TEACHER acts and we report the student's reconstruction errors on those rollouts
    ([G] Tables 2-3: object position [mm], orientation [rad], relative orientation [rad], scale [%], mass [%]).

    python scripts/eval_student.py --headless --checkpoint <student.pt> --seed 0
    python scripts/eval_student.py --headless --checkpoint <student.pt> --mode recon --teacher <teacher.pt>
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="GoalDex-Student-Allegro-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--teacher", type=str, default=None, help="Teacher checkpoint (needed for --mode recon).")
parser.add_argument("--mode", choices=["policy", "recon"], default="policy")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes_per_env", type=int, default=2)
parser.add_argument("--recon_steps", type=int, default=900, help="Steps per env for --mode recon.")
parser.add_argument("--threshold", type=float, default=0.4)
parser.add_argument("--consecutive", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_steps", type=int, default=200000, help="Safety cap on env steps.")
parser.add_argument("--masking_device", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app = AppLauncher(args_cli).app

import json  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.assets import OBJECT_NAMES  # noqa: E402
from goaldex.learning.online_dagger import RECON_DIM, load_teacher  # noqa: E402
from goaldex.learning.student_policy import GoalDexStudentPolicy  # noqa: E402
from goaldex.tasks.inhand.mdp.events import get_object_class_ids  # noqa: E402
from goaldex.utils import PhysXErrorGuard  # noqa: E402


def build_student(ckpt, prop_dim, num_actions, device):
    state = torch.load(ckpt, map_location=device, weights_only=False)
    pcfg = dict(state["cfg"]["policy"])
    pcfg["pretrained_backbone"] = False  # weights come from the checkpoint
    policy = GoalDexStudentPolicy(prop_dim=prop_dim, num_actions=num_actions, recon_dim=RECON_DIM, **pcfg).to(device)
    policy.load_state_dict(state["model"])
    policy.eval()
    return policy, state


def quat_angle(q1, q2):
    return math_utils.quat_error_magnitude(math_utils.normalize(q1), math_utils.normalize(q2))


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    env_cfg.commands.object_pose.success_threshold = args_cli.threshold
    if args_cli.masking_device is not None:
        env_cfg.observations.images.rgb.params["masking_storage_device"] = args_cli.masking_device
    if args_cli.mode == "recon":
        # teacher acts; goals advance on true success at the evaluation threshold
        env_cfg.commands.object_pose.external_success = False
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    guard = PhysXErrorGuard().install()
    guard.wrap_step(env)
    dev = env.device
    N = env.num_envs
    obs, _ = env.reset()
    policy, state = build_student(args_cli.checkpoint, obs["policy"].shape[-1], env.action_manager.total_action_dim, dev)
    hidden = policy.init_hidden(N, dev)
    cmd = env.command_manager.get_term("object_pose")
    class_ids = get_object_class_ids(env).cpu().numpy()
    out_dir = os.path.dirname(os.path.abspath(args_cli.checkpoint))

    if args_cli.mode == "recon":
        if args_cli.teacher is None:
            raise ValueError("--mode recon needs --teacher")
        tcfg = load_cfg_from_registry(state["cfg"]["teacher_task"], "rsl_rl_cfg_entry_point")
        teacher, rs = load_teacher(obs, tcfg, args_cli.teacher, env.action_manager.total_action_dim, dev)
        norm = teacher.actor_obs_normalizer
        mean, std = norm._mean[0, rs], norm._std[0, rs] + norm.eps
        errs = {k: [] for k in ("object_position_mm", "object_orientation_rad", "relative_orientation_rad",
                                "scale_pct", "mass_pct")}
        with torch.no_grad():
            for _ in range(args_cli.recon_steps):
                out, hidden = policy.forward_step(obs["policy"], obs["images"]["rgb"], hidden)
                pred = out["recon"].float() * std + mean
                true = obs["state"][:, :RECON_DIM]
                errs["object_position_mm"].append(1000 * (pred[:, 0:3] - true[:, 0:3]).norm(dim=-1))
                errs["object_orientation_rad"].append(quat_angle(pred[:, 3:7], true[:, 3:7]))
                errs["relative_orientation_rad"].append(quat_angle(out["q_rel"].float(), obs["student_aux"][:, :4]))
                errs["scale_pct"].append(100 * ((pred[:, 13:16] - true[:, 13:16]).abs() / true[:, 13:16]).mean(-1))
                errs["mass_pct"].append(100 * (pred[:, 16] - true[:, 16]).abs() / true[:, 16])
                obs, _, term, trunc, _ = env.step(teacher.act_inference(obs))
                hidden[:, term | trunc] = 0.0
        res = {k: {"mean": float(torch.cat(v).mean()), "std": float(torch.cat(v).std())} for k, v in errs.items()}
        res.update({"checkpoint": args_cli.checkpoint, "teacher": args_cli.teacher, "steps_per_env": args_cli.recon_steps,
                    "num_envs": N, "seed": args_cli.seed})
        print(json.dumps(res, indent=2))
        with open(os.path.join(out_dir, f"eval_recon_seed{args_cli.seed}.json"), "w") as f:
            json.dump(res, f, indent=2)
        env.close()
        return

    thr, K = args_cli.threshold, args_cli.consecutive
    consec = torch.zeros(N, dtype=torch.long, device=dev)
    cs = torch.zeros(N, device=dev)
    declares = torch.zeros(N, device=dev)
    failures = torch.zeros(N, device=dev)
    tp = fp = fn = 0
    episodes = [[] for _ in range(N)]
    term_names = env.termination_manager.active_terms
    steps = 0
    with torch.no_grad():
        while min(len(e) for e in episodes) < args_cli.episodes_per_env and steps < args_cli.max_steps:
            out, hidden = policy.forward_step(obs["policy"], obs["images"]["rgb"], hidden)
            d_hat = policy.predicted_angle(out["q_rel"])
            pred = d_hat < thr
            true_ok = cmd.orientation_error() < thr  # state the images were rendered from
            tp += int((pred & true_ok).sum())
            fp += int((pred & ~true_ok).sum())
            fn += int((~pred & true_ok).sum())
            consec = torch.where(pred, consec + 1, torch.zeros_like(consec))
            declare = consec >= K
            success = declare & true_ok
            cmd.request_goal_update(declare, success)
            consec[declare] = 0
            cs += success.float()
            declares += declare.float()
            failures += (declare & ~true_ok).float()
            obs, _, term, trunc, _ = env.step(out["mu"].float())
            steps += 1
            done = (term | trunc).nonzero(as_tuple=False).squeeze(-1).tolist()
            for i in done:
                reason = [n for n in term_names if bool(env.termination_manager.get_term(n)[i])]
                episodes[i].append({"cs": float(cs[i]), "declares": float(declares[i]), "pred_failures": float(failures[i]),
                                    "reason": reason[0] if reason else "unknown"})
            if done:
                d = torch.tensor(done, device=dev)
                cs[d] = 0
                declares[d] = 0
                failures[d] = 0
                consec[d] = 0
                hidden[:, d] = 0.0
    # only the first `episodes_per_env` episodes of every env count
    rows = [(i, e) for i in range(N) for e in episodes[i][: args_cli.episodes_per_env]]
    cs_all = np.array([e["cs"] for _, e in rows])
    dec_all = sum(e["declares"] for _, e in rows)
    fail_all = sum(e["pred_failures"] for _, e in rows)
    tts = (cmd.tts_sum.sum() / cmd.tts_count.sum().clamp(min=1)).item()
    res = {
        "checkpoint": args_cli.checkpoint,
        "seed": args_cli.seed,
        "num_episodes": len(rows),
        "complete": bool(min(len(e) for e in episodes) >= args_cli.episodes_per_env),
        "consecutive_successes_mean": float(cs_all.mean()) if len(rows) else float("nan"),
        "consecutive_successes_std": float(cs_all.std()) if len(rows) else float("nan"),
        "time_to_success_s": tts,
        "prediction_failure_rate": fail_all / max(dec_all, 1.0),
        "f1_completion": 2 * tp / max(2 * tp + fp + fn, 1),
        "termination_reasons": {r: sum(1 for _, e in rows if e["reason"] == r) for r in set(e["reason"] for _, e in rows)},
        "per_object_cs": {OBJECT_NAMES[c]: float(np.mean([e["cs"] for i, e in rows if class_ids[i] == c]))
                          for c in sorted(set(class_ids.tolist())) if any(class_ids[i] == c for i, _ in rows)},
        "threshold_rad": thr,
        "consecutive_predictions": K,
        "env_steps": steps,
    }
    print(json.dumps(res, indent=2))
    with open(os.path.join(out_dir, f"eval_student_seed{args_cli.seed}.json"), "w") as f:
        json.dump(res, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    app.close()
