"""Force the goal-success code paths that random/early policies never reach.

--mode train (GoalDex-Student-Allegro-v0, automatic success at 0.1 rad):
    the object of envs 0,1 is teleported to its goal orientation -> after one step their goal must be resampled,
    consecutive_success +1, tts_count +1, and the goal image re-rendered; envs 2,3 untouched.
--mode play (GoalDex-Student-Allegro-Play-v0, external success as in eval_student.py):
    request_goal_update(update=[1,1,0,0], success=[1,0,0,0]) -> env0 success (+1 CS, new goal),
    env1 prediction failure (new goal, no credit), envs 2,3 untouched.

    python scripts/tools/test_goal_paths.py --headless --mode train
    python scripts/tools/test_goal_paths.py --headless --mode play
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["train", "play"], required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import goaldex  # noqa: F401, E402

task = "GoalDex-Student-Allegro-v0" if args.mode == "train" else "GoalDex-Student-Allegro-Play-v0"
cfg = parse_env_cfg(task, device=args.device, num_envs=4)
cfg.observations.images.rgb.params["hold_prob"] = 0.0
env = gym.make(task, cfg=cfg).unwrapped
obs, _ = env.reset()
cmd = env.command_manager.get_term("object_pose")
obj = env.scene["object"]
act = torch.zeros(4, env.action_manager.total_action_dim, device=env.device)
for _ in range(3):
    obs, *_ = env.step(act)

goal_before = cmd.quat_command_w.clone()
img_before = obs["images"]["rgb"][:, 1].clone()
cs_before = cmd.metrics["consecutive_success"].clone()
tts_before = cmd.tts_count.clone()
expect_new_goal = torch.tensor([True, True, False, False], device=env.device)

if args.mode == "train":
    expect_cs = torch.tensor([1.0, 1.0, 0.0, 0.0], device=env.device)
    # a teleported object is pushed by the fingers during the 4 physics sub-steps (~0.15 rad observed), so the
    # check uses a 0.5 rad threshold; the code path is identical for any threshold
    cmd.cfg.success_threshold = 0.5
    ids = torch.tensor([0, 1], device=env.device)
    pose = obj.data.root_state_w[ids, :7].clone()
    pose[:, 3:7] = cmd.quat_command_w[ids]
    obj.write_root_pose_to_sim(pose, ids)
    obj.write_root_velocity_to_sim(torch.zeros(2, 6, device=env.device), ids)
    print(f"[test] err right after teleport {cmd.orientation_error().tolist()}")
    print(f"[test] obj quat {obj.data.root_quat_w[:2].tolist()}\n[test] goal quat {cmd.quat_command_w[:2].tolist()}")
else:
    expect_cs = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    cmd.request_goal_update(expect_new_goal.clone(), torch.tensor([True, False, False, False], device=env.device))

obs, _, term, trunc, _ = env.step(act)
print(f"[test] err after step (vs new goal) {cmd.orientation_error().tolist()}; metrics err {cmd.metrics['orientation_error'].tolist()}")
print(f"[test] obj quat after {obj.data.root_quat_w[:2].tolist()}")
done = term | trunc
goal_changed = (cmd.quat_command_w != goal_before).any(-1)
img_changed = (obs["images"]["rgb"][:, 1].int() - img_before.int()).abs().flatten(1).max(-1).values > 0
d_cs = cmd.metrics["consecutive_success"] - cs_before
d_tts = cmd.tts_count - tts_before
print(f"[test] done        {done.tolist()}")
print(f"[test] goal changed {goal_changed.tolist()}  expected {expect_new_goal.tolist()}")
print(f"[test] goal img chg {img_changed.tolist()}")
print(f"[test] d_CS        {d_cs.tolist()}  expected {expect_cs.tolist()}")
print(f"[test] d_tts_count {d_tts.tolist()}")
print(f"[test] time_since_success {cmd.metrics['time_since_success'].tolist()}")
ok = (~done).all() and bool((goal_changed == expect_new_goal).all()) and bool((img_changed == expect_new_goal).all())
ok = ok and bool(torch.allclose(d_cs, expect_cs)) and bool(torch.allclose(d_tts, expect_cs))
print("TEST PASSED" if ok else "TEST FAILED")
sys.stdout.flush()
env.close()
app.close()
