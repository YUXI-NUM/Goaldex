"""PPO configuration of the privileged teacher ([G] Table 9)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class TeacherActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "GoalDexTeacherActorCritic"
    init_noise_std: float = 1.0
    actor_obs_normalization: bool = True  # ASSUMPTION (see learning/teacher_actor_critic.py)
    critic_obs_normalization: bool = True
    actor_hidden_dims: list = [1024, 1024, 1024, 1024]
    critic_hidden_dims: list = [1024, 1024, 1024, 1024]
    activation: str = "elu"
    goal_encoder_dims: list = [256, 256]
    goal_latent_dim: int = 64
    state_encoder_dims: list = [256, 256]
    state_latent_dim: int = 128


@configclass
class GoalDexTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000  # ASSUMPTION: not reported in [G]; [V] reports ~26-90 h of training
    save_interval = 200
    experiment_name = "goaldex_teacher"
    # [prop, goal, state, class]; the critic gets the noise-free proprioception
    obs_groups = {
        "policy": ["policy", "goal", "state", "obj_class"],
        "critic": ["critic_prop", "goal", "state", "obj_class"],
    }
    policy = TeacherActorCriticCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=12,
        learning_rate=1.0e-3,
        schedule="adaptive",
        desired_kl=0.01,
        max_grad_norm=1.0,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,  # ASSUMPTION for the surrogate clip ([V] Table XII); [G] lists "value loss clip 0.2"
        entropy_coef=0.002,
    )
