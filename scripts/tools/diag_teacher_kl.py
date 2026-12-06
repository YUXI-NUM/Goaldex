"""Diagnose why PPO's adaptive LR is pinned at its 1e-5 floor (KL > 2*desired_kl every mini-batch).

Loads a teacher checkpoint, collects one rollout exactly like rsl_rl (normalizer updated every step), then reports
  (1) KL caused only by the normalizer drifting during the rollout (no gradient step),
  (2) KL after ONE Adam step at lr=1e-5 on one mini-batch,
  (3) per-term magnitude of the normalized actor/critic observations (max |x|, 99.9th pct).

    python scripts/tools/diag_teacher_kl.py --headless --checkpoint <model.pt> --num_envs 1024
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="omit = fresh init")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iters", type=int, default=5)
parser.add_argument("--task", default="GoalDex-Teacher-Allegro-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import copy  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import goaldex  # noqa: F401, E402
from goaldex.learning import register_rsl_rl_classes  # noqa: E402


def kl(mu0, s0, mu1, s1):
    return (torch.log(s1 / s0 + 1e-5) + (s0**2 + (mu0 - mu1) ** 2) / (2 * s1**2) - 0.5).sum(-1)


register_rsl_rl_classes()
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
infos = runner.load(args.checkpoint) if args.checkpoint else None
cm = env.unwrapped.curriculum_manager
if infos and "curriculum" in infos and "performance" in cm.active_terms:
    cm._term_cfgs[cm.active_terms.index("performance")].func.load_state_dict(infos["curriculum"])
pol, alg = runner.alg.policy, runner.alg
pol.train()
print(f"[diag] noise std {pol.std.detach().cpu().numpy().round(3)}")
print(f"[diag] actor normalizer count {int(pol.actor_obs_normalizer.count)}")

# term layout of the concatenated actor/critic observations
om = env.unwrapped.observation_manager
layout = {}
for key in ("policy", "critic"):
    names = []
    for g in agent_cfg.obs_groups[key]:
        for t, d in zip(om.active_terms[g], om.group_obs_term_dim[g]):
            names.append((f"{g}/{t}", d[-1] if len(d) else 1))
    layout[key] = names

obs = env.get_observations().to(agent_cfg.device)
store_obs, store_mu, store_sigma, store_act = [], [], [], []
for _ in range(agent_cfg.num_steps_per_env):
    with torch.inference_mode():
        a = alg.act(obs)
        store_obs.append(obs.clone())
        store_mu.append(alg.transition.action_mean.clone())
        store_sigma.append(alg.transition.action_sigma.clone())
        store_act.append(a.clone())
        obs, rew, dones, extras = env.step(a.to(env.device))
        obs = obs.to(agent_cfg.device)
        alg.process_env_step(obs, rew, dones, extras)
        alg.transition.clear()

# (1) normalizer drift only
kls = []
with torch.no_grad():
    for o, mu, s in zip(store_obs, store_mu, store_sigma):
        pol.act(o)
        kls.append(kl(mu, s, pol.action_mean, pol.action_std))
kls = torch.cat(kls)
print(f"[diag] (1) KL from normalizer drift only: mean {kls.mean():.4g}  median {kls.median():.4g}  "
      f"p99 {kls.quantile(0.99):.4g}  max {kls.max():.4g}")

# (3) normalized obs magnitudes per term
with torch.no_grad():
    for key, normalizer, getter in (
        ("policy", pol.actor_obs_normalizer, pol.get_actor_obs),
        ("critic", pol.critic_obs_normalizer, pol.get_critic_obs),
    ):
        x = torch.cat([normalizer(getter(o)) for o in store_obs])
        raw = torch.cat([getter(o) for o in store_obs])
        print(f"[diag] (3) {key}: normalized |x| per term (max / p99.9 / mean-abs) ; raw max|x| ; norm std min")
        i = 0
        for name, d in layout[key]:
            xs = x[:, i : i + d].abs()
            print(f"      {name:40s} {xs.max():10.1f} {xs.flatten().quantile(0.999):8.2f} {xs.mean():7.3f}"
                  f"   raw {raw[:, i:i+d].abs().max():10.3g}   std_min {normalizer.std[i:i+d].min():.3g}")
            i += d

# (2) one Adam step at lr 1e-5 on a random mini-batch, then KL on that batch
all_obs = torch.cat(store_obs)
all_mu, all_sig, all_act = torch.cat(store_mu), torch.cat(store_sigma), torch.cat(store_act)
idx = torch.randperm(all_obs.batch_size[0], device=all_mu.device)[: all_obs.batch_size[0] // agent_cfg.algorithm.num_mini_batches]
pol_copy = copy.deepcopy(pol)
opt = torch.optim.Adam(pol_copy.parameters(), lr=1e-5)
with torch.no_grad():
    pol_copy.act(all_obs[idx])
    old_logp = pol_copy.get_actions_log_prob(all_act[idx])
    mu_before = pol_copy.action_mean.clone()
pol_copy.act(all_obs[idx])
logp = pol_copy.get_actions_log_prob(all_act[idx])
adv = torch.randn_like(logp)  # surrogate with random advantages: we only want the step size in action space
loss = -(adv * torch.exp(logp - old_logp)).mean()
opt.zero_grad()
loss.backward()
opt.step()
with torch.no_grad():
    pol_copy.act(all_obs[idx])
    k = kl(mu_before, all_sig[idx], pol_copy.action_mean, pol_copy.action_std)
    dmu = (pol_copy.action_mean - mu_before).abs()
print(f"[diag] (2) one Adam step lr=1e-5: KL mean {k.mean():.4g} max {k.max():.4g}; |dmu| mean {dmu.mean():.4g} "
      f"max {dmu.max():.4g}")
with torch.no_grad():
    print(f"[diag] action mean |mu|: mean {all_mu.abs().mean():.3g}  p99 {all_mu.abs().flatten().quantile(0.99):.3g}  "
          f"max {all_mu.abs().max():.3g}")

# (4) real PPO updates (restored optimizer state): per-mini-batch KL, grad norm, lr
import numpy as np  # noqa: E402
rec = {"kl": [], "gn": [], "lr": []}
gen = alg.storage.mini_batch_generator
stash = {}


def gen_wrap(*a, **kw):
    for b in gen(*a, **kw):
        stash["old_mu"], stash["old_sig"] = b[6], b[7]
        yield b


alg.storage.mini_batch_generator = gen_wrap
step = alg.optimizer.step


def step_wrap(*a, **kw):
    with torch.no_grad():
        rec["kl"].append(kl(stash["old_mu"], stash["old_sig"], pol.action_mean, pol.action_std).mean().item())
        rec["gn"].append(torch.norm(torch.stack([p.grad.norm() for p in pol.parameters() if p.grad is not None])).item())
        rec["lr"].append(alg.learning_rate)
        rec.setdefault("mu", []).append(pol.action_mean.abs().mean().item())
    return step(*a, **kw)


alg.optimizer.step = step_wrap
print(f"[diag] (4) restored lr {alg.learning_rate:.3g}")
for it in range(args.iters):
    rec = {"kl": [], "gn": [], "lr": [], "mu": []}
    alg.storage.clear()
    with torch.inference_mode():
        for _ in range(agent_cfg.num_steps_per_env):
            a = alg.act(obs)
            obs, rew, dones, extras = env.step(a.to(env.device))
            obs = obs.to(agent_cfg.device)
            alg.process_env_step(obs, rew, dones, extras)
        alg.compute_returns(obs)
    alg.update()
    k = np.array(rec["kl"]); g = np.array(rec["gn"])
    print(f"[diag] (4) it {it}: KL first {k[0]:.4f} | per-epoch mean {k.reshape(-1, agent_cfg.algorithm.num_mini_batches).mean(1).round(4).tolist()}"
          f" | grad-norm mean {g.mean():.3g} | lr {rec['lr'][0]:.2g}->{alg.learning_rate:.2g} | |mu| {rec['mu'][0]:.3f}->{rec['mu'][-1]:.3f}")
    if it == 0:
        print(f"[diag] (4) it0 per-minibatch KL {np.round(k[:24], 3).tolist()}")
        print(f"[diag] (4) it0 per-minibatch lr {[float('%.2g' % v) for v in rec['lr'][:24]]}")
        print(f"[diag] (4) it0 per-minibatch |mu| {np.round(rec['mu'][:24], 3).tolist()}")
sys.stdout.flush()
env.close()
app.close()
