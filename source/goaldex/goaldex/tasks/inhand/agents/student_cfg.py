"""Online-DAgger distillation config ([G] App. B.3, Table 11)."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass


@configclass
class StudentPolicyCfg:
    vis_mlp_dims: list[int] = [1024, 1024, 512, 512]  # [G] Table 11
    vis_latent_dim: int = 512  # [G] Table 11 (per image)
    prop_enc_dims: list[int] = [1024, 1024]  # [G] Table 11
    prop_latent_dim: int = 512  # [G] Table 11
    rnn_hidden_dim: int = 512  # [G] Table 11
    rnn_num_layers: int = 2  # [G] Table 11
    latent_enc_dims: list[int] = [1024, 1024]  # [G] Table 11
    feature_enc_dims: list[int] = [1024, 1024]  # [G] Table 11
    belief_dim: int = 512  # ASSUMPTION
    actor_dims: list[int] = [1024, 1024, 512, 512]  # [G] Table 11
    recon_dims: list[int] = [1024, 1024, 512, 512]  # [G] Table 11
    completion_dims: list[int] = [1024, 1024, 512, 512]  # ASSUMPTION (= recon)
    activation: str = "elu"  # [G] Table 11
    init_noise_std: float = 0.02  # [G] Table 11
    pretrained_backbone: bool = True  # ASSUMPTION (ImageNet, as the [G] pose estimator)
    freeze_bn: bool = True  # ASSUMPTION
    grad_checkpoint: bool = False  # memory saver for small GPUs (no effect on the maths)
    contrastive_on: str = "projected"  # ASSUMPTION


@configclass
class GoalDexStudentDAggerCfg:
    experiment_name: str = "goaldex_student"
    run_name: str = ""
    seed: int = 42
    device: str = "cuda:0"
    teacher_task: str = "GoalDex-Teacher-Allegro-v0"
    """Task whose ``rsl_rl_cfg_entry_point`` describes the teacher network (to rebuild it from a checkpoint)."""
    teacher_checkpoint: str = MISSING

    num_steps_per_env: int = 45  # [G] Table 11 (= TBPTT length)
    max_iterations: int = 5000  # ASSUMPTION: [G] only reports ~30 h on 2x H100
    num_learning_epochs: int = 4  # [G] Table 11
    num_mini_batches: int = 32  # [G] Table 11 (640 envs -> 20 env-sequences x 45 steps per mini-batch)
    learning_rate: float = 3.0e-4  # [G] Table 11
    max_grad_norm: float = 1.0  # ASSUMPTION
    beta_init: float = 0.9  # [G] Table 11
    beta_decay: float = 0.995  # [G] Table 11, applied once per iteration (ASSUMPTION)
    beta_cutoff: float = 0.01  # ASSUMPTION: beta := 0 below this ("student fully controls")
    lambda_recon: float = 0.2  # [G] Table 11
    lambda_cont: float = 0.1  # [G] Table 11
    contrastive_alpha: float = 2.5  # [G] Table 11
    teacher_actions_deterministic: bool = True  # ASSUMPTION: a*_T = teacher mean
    amp: bool = True  # bf16 autocast for backbones/MLPs (GRU stays fp32)
    save_interval: int = 100
    policy: StudentPolicyCfg = StudentPolicyCfg()
