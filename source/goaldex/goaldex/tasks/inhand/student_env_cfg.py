"""Visual student environment ([G] Sec. 3.3-3.4, App. B.2-B.4, Tables 10-11).

Same MDP as the teacher (dynamics, DR, terminations), plus:
  * ``images``      : [I_t, I_g] 3DGS renders, (N, 2, 3, 120, 120) uint8 ([G] Table 10),
  * ``student_aux`` : q_rel in the camera frame (4) and d_theta (1) -- targets of the task-completion and
                      contrastive losses (never fed to the student).
The teacher's groups (policy/goal/state/obj_class) stay so the teacher can act (DAgger) and so that the
reconstruction target (first 87 dims of ``state``, [G] Table 8) is available.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from .mdp import student_observations as smdp
from .teacher_env_cfg import GoalDexTeacherEnvCfg, ObservationsCfg


@configclass
class StudentObservationsCfg(ObservationsCfg):
    @configclass
    class ImagesCfg(ObsGroup):
        rgb = ObsTerm(
            func=smdp.splat_images,
            params={
                "command_name": "object_pose",
                "image_size": 120,  # [G] Table 10
                "splat_augment": True,  # [G] App. B.2 -> [V] Table I
                "image_augment": True,  # ASSUMPTION: [R] pose-estimator GS augs (ISO noise, motion blur)
                "hand_mask": True,  # [V] Sec. III-C2
                "masking_storage_device": "cpu",  # 2.7 GB table; "cuda:0" on large GPUs
                "hold_prob": 0.3,  # ASSUMPTION ([G] App. B.4 gives no numbers)
                "hold_max": 2,  # ASSUMPTION
                "render_batch_size": 64,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class StudentAuxCfg(ObsGroup):
        q_rel_cam = ObsTerm(func=smdp.relative_orientation_cam)  # 4
        orientation_error = ObsTerm(func=smdp.orientation_error_rad)  # 1

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    images: ImagesCfg = ImagesCfg()
    student_aux: StudentAuxCfg = StudentAuxCfg()


@configclass
class GoalDexStudentEnvCfg(GoalDexTeacherEnvCfg):
    observations: StudentObservationsCfg = StudentObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 640  # [G] Table 11
        self.observations.critic_prop = None  # no critic during distillation
        # ASSUMPTION: the student is distilled in the final-curriculum MDP of the converged teacher
        # (penalty weights are irrelevant for DAgger; delay at its cap; success window at its final 10 s).
        self.curriculum = None
        self.commands.object_pose.success_window_s = 10.0
        self.actions.joint_pos.max_delay_steps_init = self.actions.joint_pos.max_delay_steps_cap


@configclass
class GoalDexStudentEnvCfg_PLAY(GoalDexStudentEnvCfg):
    """Evaluation ([G] Sec. 4): 64 envs; success = predicted completion AND true error < 0.4 rad, decided by the
    evaluation script through ``GoalOrientationCommand.request_goal_update``; no 50-success cap.
    ASSUMPTION: no augmentation / visual delay / proprio noise at evaluation time."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False
        p = self.observations.images.rgb.params
        p["splat_augment"] = False
        p["image_augment"] = False
        p["hold_prob"] = 0.0
        self.terminations.max_consecutive_success = None
        self.episode_length_s = 3600.0
        self.commands.object_pose.success_threshold = 0.4
        self.commands.object_pose.external_success = True
