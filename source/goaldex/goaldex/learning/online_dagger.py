"""Online DAgger with beta-mixing for the visual student ([G] Sec. 3.3, App. B.3, Table 11).

Per iteration:
  1. Roll out ``num_steps_per_env`` steps in all envs. In every env and step the executed action is the teacher's
     with probability beta, else a sample of the student. The label is always the teacher action a*_T.
  2. ``num_learning_epochs`` passes over the rollout, split into ``num_mini_batches`` groups of env-sequences,
     each trained with truncated BPTT over the whole chunk (45 steps), starting from the stored hidden state:
        L = L_BC + lambda_recon * L_recon + lambda_cont * L_cont
        L_BC    = MSE(mu_S, a*_T)                                         (ASSUMPTION: MSE on the mean)
        L_recon = MSE(O^priv, norm_T(O_priv)) + MSE(q^_rel, q_rel^cam)    (norm_T: teacher running mean/std)
        L_cont  = MSE(exp(-alpha d_theta), cos(z_obj, z_goal))
  3. beta <- beta * decay (0 once below ``beta_cutoff``).

rsl_rl's ``Distillation`` cannot be reused: no beta-mixing, no auxiliary losses, no image observations.

Multi-GPU ([G] App. B.3: 2x H100, 320 envs per GPU): launch with torchrun; every rank simulates its own envs,
splits them into ``num_mini_batches`` and the gradients are averaged with all-reduce before each optimizer step,
so one step sees num_envs_total / num_mini_batches env-sequences, exactly as a single GPU with all envs.
(ASSUMPTION: the paper's "32 mini-batches" are per rank.) Proprio normaliser statistics are averaged over ranks
after each rollout; only rank 0 logs and saves.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from .student_policy import GoalDexStudentPolicy
from .teacher_actor_critic import GoalDexTeacherActorCritic

RECON_DIM = 87  # [G] Table 8: the first 87 dims of O_state are reconstructed


def load_teacher(obs: dict, teacher_agent_cfg, checkpoint: str, num_actions: int, device: str):
    """Rebuild the teacher actor-critic from its rsl_rl config and load a checkpoint. Returns (teacher, recon_slice)."""
    kwargs = teacher_agent_cfg.policy.to_dict()
    kwargs.pop("class_name", None)
    groups = teacher_agent_cfg.obs_groups
    obs_c = dict(obs)
    for g in groups["critic"]:
        if g not in obs_c:  # critic-only groups are absent in the student env; only shapes are needed
            obs_c[g] = obs["policy"]
    teacher = GoalDexTeacherActorCritic(obs_c, groups, num_actions, **kwargs).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    teacher.load_state_dict(state["model_state_dict"])
    teacher.eval()
    # location of O_state[:87] inside the actor input [prop, goal, state, class]
    off = 0
    for g in groups["policy"]:
        if g == "state":
            break
        off += obs[g].shape[-1]
    return teacher, slice(off, off + RECON_DIM)


class StudentDAggerRunner:
    def __init__(self, env, cfg, teacher_agent_cfg, log_dir: str | None, device: str):
        self.env = env  # isaaclab ManagerBasedRLEnv (unwrapped)
        self.cfg = cfg
        self.device = device
        self.log_dir = log_dir
        self.num_envs = env.num_envs
        self.num_actions = env.action_manager.total_action_dim
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.rank = int(os.getenv("RANK", "0"))
        self.distributed = self.world_size > 1
        if self.distributed and not dist.is_initialized():
            dist.init_process_group(backend="nccl", rank=self.rank, world_size=self.world_size)
        if self.rank != 0:
            log_dir = None
            self.log_dir = None

        self.obs, _ = env.reset()
        self.teacher, self.recon_slice = load_teacher(
            self.obs, teacher_agent_cfg, cfg.teacher_checkpoint, self.num_actions, device
        )
        norm = self.teacher.actor_obs_normalizer
        self.recon_mean = norm._mean[0, self.recon_slice].clone()
        self.recon_std = norm._std[0, self.recon_slice].clone() + norm.eps

        prop_dim = self.obs["policy"].shape[-1]
        self.policy = GoalDexStudentPolicy(prop_dim=prop_dim, num_actions=self.num_actions, recon_dim=RECON_DIM,
                                           **cfg.policy.to_dict()).to(device)
        self.policy.train()
        if self.distributed:  # identical initial weights on every rank
            for t in self.policy.state_dict().values():
                dist.broadcast(t, src=0)
        self.optimizer = torch.optim.Adam([p for p in self.policy.parameters() if p.requires_grad], lr=cfg.learning_rate)
        self.hidden = self.policy.init_hidden(self.num_envs, device)
        self.beta = cfg.beta_init
        self.it = 0
        self._alloc_storage()
        self.writer = SummaryWriter(log_dir) if log_dir else None
        self.ep_log = defaultdict(list)

    # ----------------------------------------------------------------------------------------------------------
    def _alloc_storage(self):
        T, N, d = self.cfg.num_steps_per_env, self.num_envs, self.device
        img = self.obs["images"]["rgb"]
        self.s_prop = torch.zeros(T, N, self.obs["policy"].shape[-1], device=d)
        self.s_img = torch.zeros(T, N, *img.shape[1:], dtype=torch.uint8, device=d)
        self.s_act_t = torch.zeros(T, N, self.num_actions, device=d)
        self.s_recon = torch.zeros(T, N, RECON_DIM, device=d)
        self.s_qrel = torch.zeros(T, N, 4, device=d)
        self.s_dtheta = torch.zeros(T, N, device=d)
        self.s_dones = torch.zeros(T, N, dtype=torch.bool, device=d)
        self.s_hidden0 = torch.zeros_like(self.hidden)

    def recon_target(self, obs) -> torch.Tensor:
        return (obs["state"][:, :RECON_DIM] - self.recon_mean) / self.recon_std

    def teacher_action(self, obs) -> torch.Tensor:
        if self.cfg.teacher_actions_deterministic:
            return self.teacher.act_inference(obs)
        return self.teacher.act(obs)

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.cfg.amp)

    # ----------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def collect(self) -> dict[str, float]:
        stats = defaultdict(float)
        self.s_hidden0.copy_(self.hidden)
        for t in range(self.cfg.num_steps_per_env):
            obs = self.obs
            prop, img = obs["policy"], obs["images"]["rgb"]
            self.policy.prop_norm.update(prop)
            with self._autocast():
                out, self.hidden = self.policy.forward_step(prop, img, self.hidden)
            a_student = self.policy.sample(out["mu"].float())
            a_teacher = self.teacher_action(obs)
            use_teacher = torch.rand(self.num_envs, device=self.device) < self.beta
            action = torch.where(use_teacher.unsqueeze(-1), a_teacher, a_student)

            aux = obs["student_aux"]
            self.s_prop[t] = prop
            self.s_img[t] = img
            self.s_act_t[t] = a_teacher
            self.s_recon[t] = self.recon_target(obs)
            self.s_qrel[t] = aux[:, :4]
            self.s_dtheta[t] = aux[:, 4]
            # online diagnostics of the completion head ([G] Sec. 4 uses 0.4 rad)
            pred = self.policy.predicted_angle(out["q_rel"]) < 0.4
            true = aux[:, 4] < 0.4
            stats["tp"] += float((pred & true).sum())
            stats["fp"] += float((pred & ~true).sum())
            stats["fn"] += float((~pred & true).sum())
            stats["teacher_frac"] += float(use_teacher.float().mean())
            stats["bc_rollout"] += float(((out["mu"].float() - a_teacher) ** 2).mean())

            self.obs, _, terminated, truncated, extras = self.env.step(action)
            dones = terminated | truncated
            self.s_dones[t] = dones
            self.hidden[:, dones] = 0.0
            for k, v in extras.get("log", {}).items():
                self.ep_log[k].append(float(v) if not torch.is_tensor(v) else float(v.float().mean()))
        if self.distributed:
            norm = self.policy.prop_norm
            for buf in (norm._mean, norm._var):
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                buf /= self.world_size
            norm._std.copy_(torch.sqrt(norm._var))
        T = self.cfg.num_steps_per_env
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        return {
            "Rollout/teacher_action_fraction": stats["teacher_frac"] / T,
            "Rollout/bc_mse": stats["bc_rollout"] / T,
            "Rollout/completion_f1@0.4": 2 * tp / max(2 * tp + fp + fn, 1.0),
        }

    def update(self) -> dict[str, float]:
        cfg = self.cfg
        N = self.num_envs
        mb = max(N // cfg.num_mini_batches, 1)
        sums = defaultdict(float)
        n = 0
        for _ in range(cfg.num_learning_epochs):
            for idx in torch.randperm(N, device=self.device).split(mb):
                with self._autocast():
                    out = self.policy.forward_sequence(
                        self.s_prop[:, idx], self.s_img[:, idx], self.s_hidden0[:, idx], self.s_dones[:, idx]
                    )
                loss_bc = F.mse_loss(out["mu"].float(), self.s_act_t[:, idx])
                loss_rec = F.mse_loss(out["recon"].float(), self.s_recon[:, idx])
                loss_q = F.mse_loss(out["q_rel"].float(), self.s_qrel[:, idx])
                sim = F.cosine_similarity(out["c_obj"].float(), out["c_goal"].float(), dim=-1)
                loss_cont = F.mse_loss(sim, torch.exp(-cfg.contrastive_alpha * self.s_dtheta[:, idx]))
                loss = loss_bc + cfg.lambda_recon * (loss_rec + loss_q) + cfg.lambda_cont * loss_cont
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.distributed:
                    self._all_reduce_grads()
                gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                for k, v in (("bc", loss_bc), ("recon", loss_rec), ("q_rel", loss_q), ("contrastive", loss_cont),
                             ("total", loss), ("grad_norm", gn)):
                    sums[k] += float(v)
                n += 1
        return {f"Loss/{k}": v / n for k, v in sums.items()}

    def _all_reduce_grads(self):
        grads = [p.grad for p in self.policy.parameters() if p.grad is not None]
        flat = torch.cat([g.flatten() for g in grads])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= self.world_size
        i = 0
        for g in grads:
            n = g.numel()
            g.copy_(flat[i : i + n].view_as(g))
            i += n

    # ----------------------------------------------------------------------------------------------------------
    def learn(self, num_iterations: int):
        start = self.it
        for it in range(start, start + num_iterations):
            t0 = time.time()
            roll = self.collect()
            t1 = time.time()
            losses = self.update()
            t2 = time.time()
            self.it = it + 1
            log = {**roll, **losses, "DAgger/beta": self.beta}
            for k, v in self.ep_log.items():
                if v:
                    log[k] = statistics.fmean(v)
            self.ep_log.clear()
            steps = self.cfg.num_steps_per_env * self.num_envs
            log["Perf/steps_per_s"] = steps / (t2 - t0)
            log["Perf/collection_s"], log["Perf/learning_s"] = t1 - t0, t2 - t1
            if torch.cuda.is_available():
                log["Perf/max_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
            self._print(it, log)
            if self.writer:
                for k, v in log.items():
                    self.writer.add_scalar(k, v, it)
            # beta schedule ([G] Table 11)
            self.beta *= self.cfg.beta_decay
            if self.beta < self.cfg.beta_cutoff:
                self.beta = 0.0
            if self.log_dir and (self.it % self.cfg.save_interval == 0):
                self.save(os.path.join(self.log_dir, f"model_{self.it}.pt"))
        if self.log_dir and self.it % self.cfg.save_interval != 0:
            self.save(os.path.join(self.log_dir, f"model_{self.it}.pt"))

    def _print(self, it, log):
        if self.rank != 0:
            return
        keys = ["Loss/bc", "Loss/recon", "Loss/q_rel", "Loss/contrastive", "Rollout/completion_f1@0.4", "DAgger/beta",
                "Metrics/object_pose/consecutive_success", "Episode_Termination/object_dropped", "Perf/steps_per_s",
                "Perf/max_mem_GB"]
        s = " | ".join(f"{k.split('/')[-1]} {log[k]:.4g}" for k in keys if k in log)
        print(f"[student it {it}] {s}", flush=True)

    def save(self, path: str):
        torch.save({"model": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(), "iter": self.it,
                    "beta": self.beta, "cfg": self.cfg.to_dict()}, path)
        print(f"[INFO] saved {path}")

    def load(self, path: str, load_optimizer: bool = True):
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(state["model"])
        if load_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        self.it, self.beta = state["iter"], state["beta"]
