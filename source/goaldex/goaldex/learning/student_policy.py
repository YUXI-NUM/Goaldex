"""Visual student policy ([G] Sec. 3.3-3.4, App. B.3, Fig. 2, Table 11).

    z_obj  = VisMLP_obj (ResNet34_theta(I_t))      ResNet: 512, VisMLP hidden [1024,1024,512,512] -> 512
    z_goal = VisMLP_goal(ResNet34_phi  (I_g))      (two independent backbones = "Ours" in [G] Table 3)
    z_prop = PropMLP(norm(O_prop))                 hidden [1024,1024] -> 512
    x_t    = [z_obj, z_goal, z_prop]               1536
    h_t    = GRU_2x512(x_t, h_{t-1})
    b_t    = LatentEnc(h_t) + FeatureEnc(x_t)      hidden [1024,1024] -> belief_dim (skip connection)
    mu_t   = Actor(b_t)                            hidden [1024,1024,512,512] -> 16,  sigma_0 = 0.02
    O^priv = Recon(b_t)                            hidden [1024,1024,512,512] -> 87
    q^_rel = Completion(b_t)                       ASSUMPTION: same dims as Recon -> 4

Reading of Table 11 (ASSUMPTION): "... Dims" lists hidden layers (as for the teacher, Table 9) and the
"... Latent Dim" rows give the output sizes; the belief size (outputs of LatentEnc/FeatureEnc) is not given and
set to 512. Other ASSUMPTIONs: ImageNet-initialised backbones fine-tuned end to end with frozen BatchNorm
statistics (tiny per-GPU batches), raw 120x120 input (no resize to 224), ELU everywhere, proprio normalised
with the student's own running mean/std.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.checkpoint import checkpoint

from rsl_rl.networks import MLP, EmpiricalNormalization

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetEncoder(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_bn: bool = True, grad_checkpoint: bool = False):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.pool = net.avgpool
        self.freeze_bn = freeze_bn
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, img_uint8: torch.Tensor) -> torch.Tensor:
        x = (img_uint8.float() / 255.0 - self.mean) / self.std
        x = self.stem(x)
        for layer in self.layers:
            if self.grad_checkpoint and self.training and x.requires_grad:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return torch.flatten(self.pool(x), 1)  # (B, 512)


class GoalDexStudentPolicy(nn.Module):
    def __init__(
        self,
        prop_dim: int = 81,
        num_actions: int = 16,
        recon_dim: int = 87,
        completion_dim: int = 4,
        vis_mlp_dims=(1024, 1024, 512, 512),
        vis_latent_dim: int = 512,
        prop_enc_dims=(1024, 1024),
        prop_latent_dim: int = 512,
        rnn_hidden_dim: int = 512,
        rnn_num_layers: int = 2,
        latent_enc_dims=(1024, 1024),
        feature_enc_dims=(1024, 1024),
        belief_dim: int = 512,
        actor_dims=(1024, 1024, 512, 512),
        recon_dims=(1024, 1024, 512, 512),
        completion_dims=(1024, 1024, 512, 512),
        activation: str = "elu",
        init_noise_std: float = 0.02,
        pretrained_backbone: bool = True,
        freeze_bn: bool = True,
        grad_checkpoint: bool = False,
        contrastive_on: str = "projected",  # "projected" (ASSUMPTION) | "backbone"
    ):
        super().__init__()
        self.enc_obj = ResNetEncoder(pretrained_backbone, freeze_bn, grad_checkpoint)  # f_theta
        self.enc_goal = ResNetEncoder(pretrained_backbone, freeze_bn, grad_checkpoint)  # f_phi
        self.proj_obj = MLP(512, vis_latent_dim, list(vis_mlp_dims), activation)
        self.proj_goal = MLP(512, vis_latent_dim, list(vis_mlp_dims), activation)
        self.prop_norm = EmpiricalNormalization(prop_dim)
        self.prop_enc = MLP(prop_dim, prop_latent_dim, list(prop_enc_dims), activation)
        x_dim = 2 * vis_latent_dim + prop_latent_dim
        self.rnn = nn.GRU(x_dim, rnn_hidden_dim, num_layers=rnn_num_layers)
        self.latent_enc = MLP(rnn_hidden_dim, belief_dim, list(latent_enc_dims), activation)
        self.feature_enc = MLP(x_dim, belief_dim, list(feature_enc_dims), activation)
        self.actor = MLP(belief_dim, num_actions, list(actor_dims), activation)
        self.recon = MLP(belief_dim, recon_dim, list(recon_dims), activation)
        self.completion = MLP(belief_dim, completion_dim, list(completion_dims), activation)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions), requires_grad=False)
        self.rnn_num_layers, self.rnn_hidden_dim = rnn_num_layers, rnn_hidden_dim
        if contrastive_on not in ("projected", "backbone"):
            raise ValueError(contrastive_on)
        self.contrastive_on = contrastive_on

    # ----------------------------------------------------------------------------------------------------------
    def init_hidden(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(self.rnn_num_layers, batch, self.rnn_hidden_dim, device=device)

    def encode(self, prop: torch.Tensor, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """prop (B, P) raw; images (B, 2, 3, H, W) uint8 -> x_t (B, 1536) and the contrastive embeddings."""
        f_obj = self.enc_obj(images[:, 0])
        f_goal = self.enc_goal(images[:, 1])
        z_obj, z_goal = self.proj_obj(f_obj), self.proj_goal(f_goal)
        z_prop = self.prop_enc(self.prop_norm(prop))
        x = torch.cat((z_obj, z_goal, z_prop), dim=-1)
        if self.contrastive_on == "projected":
            return {"x": x, "c_obj": z_obj, "c_goal": z_goal}
        return {"x": x, "c_obj": f_obj, "c_goal": f_goal}

    def heads(self, x: torch.Tensor, h: torch.Tensor) -> dict[str, torch.Tensor]:
        b = self.latent_enc(h) + self.feature_enc(x)
        return {"mu": self.actor(b), "recon": self.recon(b), "q_rel": self.completion(b)}

    def _rnn(self, x_seq: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # cuDNN GRU in fp32 even under autocast
        with torch.autocast(device_type=x_seq.device.type, enabled=False):
            return self.rnn(x_seq.float(), h.float())

    # ----------------------------------------------------------------------------------------------------------
    def forward_step(self, prop, images, hidden):
        """One control step for B envs. Returns (outputs dict, new hidden)."""
        enc = self.encode(prop, images)
        out, hidden = self._rnn(enc["x"].unsqueeze(0), hidden)
        res = self.heads(enc["x"], out.squeeze(0).to(enc["x"].dtype))
        res.update(enc)
        return res, hidden

    def forward_sequence(self, prop, images, hidden0, dones):
        """Truncated BPTT over a rollout chunk. prop (T, B, P), images (T, B, 2, 3, H, W), hidden0 (L, B, H),
        dones (T, B) -- dones[t] resets the hidden state *after* step t. Returns dict of (T, B, ...)."""
        T, B = prop.shape[:2]
        enc = self.encode(prop.flatten(0, 1), images.flatten(0, 1))
        x = enc["x"].view(T, B, -1)
        h = hidden0
        outs = []
        for t in range(T):
            o, h = self._rnn(x[t : t + 1], h)
            outs.append(o)
            h = h * (1.0 - dones[t].float()).view(1, B, 1)
        h_seq = torch.cat(outs, dim=0).to(x.dtype)
        res = self.heads(x.flatten(0, 1), h_seq.flatten(0, 1))
        res.update({k: v for k, v in enc.items() if k != "x"})
        return {k: v.view(T, B, *v.shape[1:]) for k, v in res.items()}

    def sample(self, mu: torch.Tensor) -> torch.Tensor:
        return mu + self.std * torch.randn_like(mu)

    @staticmethod
    def predicted_angle(q_rel: torch.Tensor) -> torch.Tensor:
        """d^_theta(q^_rel): geodesic angle of the (normalised) predicted relative rotation."""
        q = F.normalize(q_rel.float(), dim=-1)
        return 2.0 * torch.acos(q[..., 0].abs().clamp(max=1.0))
