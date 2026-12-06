"""Privileged teacher actor-critic ([G] App. B.1, Table 9).

    z_goal  = MLP_[256,256](O_goal)                -> 64
    z_state = MLP_[256,256]([O_state, O_class])    -> 128
    actor   = MLP_[1024,1024,1024,1024]([O_prop, z_goal, z_state]) -> 16
    critic  = same structure, own encoders, clean (noise-free) O_prop          (ASSUMPTION: separate encoders)

Inputs are normalized with running mean/std (rsl_rl EmpiricalNormalization). ASSUMPTION: [G] does not say the
teacher normalizes inputs, but App. B.3 says the student's reconstruction targets are normalized "using running
estimates of the mean and standard deviation computed during teacher training", which we take from here.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP, EmpiricalNormalization


class _EncodedMLP(nn.Module):
    def __init__(self, dims: dict[str, int], cfg: dict, out_dim: int, hidden: list[int], activation: str):
        super().__init__()
        self.prop_dim, self.goal_dim, self.state_dim = dims["prop"], dims["goal"], dims["state"]
        self.goal_enc = MLP(self.goal_dim, cfg["goal_latent_dim"], cfg["goal_encoder_dims"], activation)
        self.state_enc = MLP(self.state_dim, cfg["state_latent_dim"], cfg["state_encoder_dims"], activation)
        in_dim = self.prop_dim + cfg["goal_latent_dim"] + cfg["state_latent_dim"]
        self.head = MLP(in_dim, out_dim, hidden, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prop, goal, state = torch.split(x, [self.prop_dim, self.goal_dim, self.state_dim], dim=-1)
        return self.head(torch.cat((prop, self.goal_enc(goal), self.state_enc(state)), dim=-1))


class GoalDexTeacherActorCritic(ActorCritic):
    """Drop-in replacement for :class:`rsl_rl.modules.ActorCritic`.

    ``obs_groups["policy"]`` / ``obs_groups["critic"]`` must be ordered as [prop, goal, state, class]; the state
    encoder consumes [state, class] (they are adjacent after concatenation).
    """

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization: bool = True,
        critic_obs_normalization: bool = True,
        actor_hidden_dims=(1024, 1024, 1024, 1024),
        critic_hidden_dims=(1024, 1024, 1024, 1024),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        goal_encoder_dims=(256, 256),
        goal_latent_dim: int = 64,
        state_encoder_dims=(256, 256),
        state_latent_dim: int = 128,
        **kwargs,
    ):
        if kwargs:
            print(f"GoalDexTeacherActorCritic: ignoring unexpected arguments {list(kwargs)}")
        nn.Module.__init__(self)
        self.obs_groups = obs_groups
        for key in ("policy", "critic"):
            if len(obs_groups[key]) != 4:
                raise ValueError(f"obs_groups['{key}'] must be [prop, goal, state, class]; got {obs_groups[key]}")
        enc_cfg = {
            "goal_encoder_dims": list(goal_encoder_dims),
            "goal_latent_dim": goal_latent_dim,
            "state_encoder_dims": list(state_encoder_dims),
            "state_latent_dim": state_latent_dim,
        }

        def dims(key):
            p, g, s, c = (obs[name].shape[-1] for name in obs_groups[key])
            return {"prop": p, "goal": g, "state": s + c}

        self.actor_dims, self.critic_dims = dims("policy"), dims("critic")
        num_actor_obs, num_critic_obs = sum(self.actor_dims.values()), sum(self.critic_dims.values())

        self.actor = _EncodedMLP(self.actor_dims, enc_cfg, num_actions, list(actor_hidden_dims), activation)
        self.critic = _EncodedMLP(self.critic_dims, enc_cfg, 1, list(critic_hidden_dims), activation)
        print(f"Teacher actor: {self.actor}\nTeacher critic: {self.critic}")

        self.actor_obs_normalization = actor_obs_normalization
        self.actor_obs_normalizer = (
            EmpiricalNormalization(num_actor_obs) if actor_obs_normalization else torch.nn.Identity()
        )
        self.critic_obs_normalization = critic_obs_normalization
        self.critic_obs_normalizer = (
            EmpiricalNormalization(num_critic_obs) if critic_obs_normalization else torch.nn.Identity()
        )

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {noise_std_type}")
        self.distribution = None
        torch.distributions.Normal.set_default_validate_args(False)
