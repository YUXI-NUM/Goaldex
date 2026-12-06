"""Privileged-teacher environment for multi-object in-hand reorientation ([G] Sec. 3.2, App. B.1, Table 8).

Source tags used in comments:
  [G]  GoalDex (arXiv:2611.02171)       [V]  ViserDex (arXiv:2604.11138)
  [R]  ViserDex code release            ASSUMPTION  not specified in [G]/[V]; our choice
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.simulation_cfg import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as Gnoise

from isaaclab_tasks.manager_based.manipulation.inhand.mdp.events import reset_joints_within_limits_range

from goaldex.assets import ALLEGRO_HAND_CFG, FINGERTIP_BODY_REGEX, FINGERTIP_PAD_REGEX, OBJECT_NAMES, OBJECT_USD_PATHS

from . import mdp

NUM_OBJECTS = len(OBJECT_NAMES)
POLICY_DT = 1.0 / 30.0  # [G] App. B.4: policy runs at 30 Hz

##
# Scene
##


@configclass
class InHandSceneCfg(InteractiveSceneCfg):
    robot = ALLEGRO_HAND_CFG

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/object",
        spawn=mdp.TaggedMultiAssetSpawnerCfg(
            assets_cfg=[sim_utils.UsdFileCfg(usd_path=p) for p in OBJECT_USD_PATHS],
            random_choice=False,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1000.0,
            ),
            # NOTE: the object USDs carry measured masses (e.g. cube 0.07 kg, globe 0.02 kg) which take precedence
            # over density in PhysX, so [R]'s `density=500` override has no effect and is omitted here.
            # ASSUMPTION: mass therefore does not grow with the randomized scale; it is randomized by `object_mass`.
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.02, 0.0, 0.565), rot=(1.0, 0.0, 0.0, 0.0)),  # [R]
    )

    # net contact force on the object ([G] Table 8 "Object Forces") and on the 4 fingertips ("Fingertip Forces")
    object_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/object", update_period=0.0, history_length=1)
    fingertip_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + FINGERTIP_BODY_REGEX, update_period=0.0, history_length=1
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/domeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )


##
# MDP
##


@configclass
class CommandsCfg:
    object_pose = mdp.GoalOrientationCommandCfg(
        asset_name="object",
        init_pos_offset=(0.0, 0.0, -0.04),  # [R]
        success_threshold=0.1,  # [V] Table IX
        success_window_s=20.0,  # initial value; curriculum narrows it to 10 s ([V] App. B-A1c)
        debug_vis=False,
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.RandomizedEMAJointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], rescale_to_limits=True, alpha_range=(0.08, 0.2)
    )


@configclass
class ObservationsCfg:
    """Observation groups of [G] Table 8. Total = 81 + 11 + 110 + 5 = 207."""

    @configclass
    class PropCfg(ObsGroup):
        """O_prop (81). The actor's copy is corrupted with noise ([V] App. B-A3)."""

        joint_pos = ObsTerm(func=mdp.joint_pos_limit_normalized, noise=Gnoise(std=0.005))  # 16 (noise: [R])
        action_history = ObsTerm(func=mdp.last_action, history_length=4)  # 64
        remaining_time = ObsTerm(func=mdp.remaining_time)  # 1

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticPropCfg(PropCfg):
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class GoalCfg(ObsGroup):
        """O_goal (11)."""

        goal_position = ObsTerm(func=mdp.goal_position)  # 3
        goal_orientation = ObsTerm(func=mdp.goal_orientation)  # 4
        goal_quat_diff = ObsTerm(func=mdp.goal_quat_diff)  # 4

    @configclass
    class StateCfg(ObsGroup):
        """O_state (110). The first 87 dims are the student's reconstruction targets ([G] Table 8)."""

        # -- reconstructed (87)
        object_pos = ObsTerm(func=mdp.object_pos_e)  # 3
        object_quat = ObsTerm(func=mdp.object_quat)  # 4
        object_vel = ObsTerm(func=mdp.object_velocities)  # 6
        object_scale = ObsTerm(func=mdp.object_scale)  # 3
        object_mass = ObsTerm(func=mdp.object_mass)  # 1
        object_forces = ObsTerm(func=mdp.contact_forces, params={"sensor_name": "object_contact"})  # 3
        joint_vel = ObsTerm(func=mdp.joint_vel)  # 16
        robot_scale = ObsTerm(func=mdp.robot_scale)  # 3
        joint_torques = ObsTerm(func=mdp.joint_torques)  # 16
        actuator_gains = ObsTerm(func=mdp.actuator_gains)  # 32
        # -- not reconstructed (23)
        fingertip_forces = ObsTerm(func=mdp.contact_forces, params={"sensor_name": "fingertip_contact"})  # 12
        gravity = ObsTerm(func=mdp.scene_gravity)  # 3
        external_forces = ObsTerm(func=mdp.external_wrench)  # 6
        ema_alpha = ObsTerm(func=mdp.ema_alpha)  # 1
        action_delay = ObsTerm(func=mdp.action_delay)  # 1

    @configclass
    class ClassCfg(ObsGroup):
        """O_class (5)."""

        one_hot = ObsTerm(func=mdp.object_class_one_hot, params={"num_classes": NUM_OBJECTS})

    policy: PropCfg = PropCfg()
    critic_prop: CriticPropCfg = CriticPropCfg()
    goal: GoalCfg = GoalCfg()
    state: StateCfg = StateCfg()
    obj_class: ClassCfg = ClassCfg()


@configclass
class EventCfg:
    """Domain randomization of [V] Table XI; object scale from [G] Sec. 3.4."""

    # -- prestartup (USD level)
    object_scale = EventTerm(
        func=mdp.randomize_object_scale, mode="prestartup", params={"scale_range": (0.5, 1.5)}  # [G] per-axis
    )

    # -- startup
    robot_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.75, 1.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    robot_link_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=f"^(?!{FINGERTIP_PAD_REGEX}$).*"),
            "static_friction_range": (0.0, 0.3),
            "dynamic_friction_range": (0.0, 0.3),
            "restitution_range": (0.0, 0.4),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    fingertip_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FINGERTIP_PAD_REGEX),
            "static_friction_range": (0.3, 0.8),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.4),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    object_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": (0.3, 0.8),
            "dynamic_friction_range": (0.3, 0.8),
            "restitution_range": (0.0, 0.4),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # -- reset
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.75, 1.5),
            "damping_distribution_params": (0.75, 1.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.75, 1.5),
            "armature_distribution_params": (0.75, 1.5),
            "lower_limit_distribution_params": (0.95, 1.05),
            "upper_limit_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={  # [R]
            "pose_range": {
                "x": [-0.02, 0.02],
                "y": [-0.02, 0.02],
                "z": [-0.01, 0.01],
                "roll": [-3.14, 3.14],
                "pitch": [-3.14, 3.14],
                "yaw": [-3.14, 3.14],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    reset_robot_joints = EventTerm(
        func=reset_joints_within_limits_range,
        mode="reset",
        params={  # [R]
            "position_range": {".*": [0.2, 0.2]},
            "velocity_range": {".*": [0.0, 0.0]},
            "use_default_offset": True,
            "operation": "scale",
        },
    )

    # -- interval
    object_impulses = EventTerm(
        func=mdp.random_object_impulses,
        mode="interval",
        interval_range_s=(POLICY_DT, POLICY_DT),
        params={"force_scale": 2.0, "prob": 0.1, "decay": 0.5, "decay_interval_s": POLICY_DT},
    )
    gravity = EventTerm(
        func=mdp.randomize_gravity_tracked,
        mode="interval",
        interval_range_s=(0.0, 15.0),
        is_global_time=True,
        params={"delta": 0.5},
    )


@configclass
class RewardsCfg:
    """[V] Table IX. Curriculum penalties are listed with their *final* weights."""

    orientation_tracking = RewTerm(func=mdp.orientation_tracking, weight=1.0, params={"eps": 0.1})
    success_bonus = RewTerm(func=mdp.success_bonus, weight=250.0)
    # Not Isaac Lab's is_terminated_term: on Isaac Lab 2.3.0 it keeps penalizing through the episode after a drop
    # (see termination_term_penalty).
    object_dropped = RewTerm(func=mdp.termination_term_penalty, weight=-10.0, params={"term_keys": "object_dropped"})
    # -- curriculum penalties
    object_distance = RewTerm(func=mdp.object_distance_l2, weight=-20.0)
    object_velocity = RewTerm(func=mdp.object_lin_vel_l2, weight=-1.0e-3)
    joint_velocity = RewTerm(func=mdp.joint_vel_l2, weight=-8.0e-2)
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-0.80)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.12)
    joint_work = RewTerm(func=mdp.joint_work, weight=-0.12)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-50.0)


CURRICULUM_PENALTIES = [
    "object_distance",
    "object_velocity",
    "joint_velocity",
    "action_magnitude",
    "action_rate",
    "joint_work",
    "joint_torques",
]


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropped = DoneTerm(func=mdp.object_dropped, params={"threshold": 0.3})
    success_window = DoneTerm(func=mdp.success_window_exceeded)
    max_consecutive_success = DoneTerm(func=mdp.max_consecutive_success, params={"num_success": 50})


@configclass
class CurriculumCfg:
    performance = CurrTerm(
        func=mdp.performance_curriculum,
        params={
            "penalty_terms": CURRICULUM_PENALTIES,
            "cs_start": 2.0,  # ASSUMPTION: warm-up deadzone before introducing heavy Table IX penalties ([V] Fig. 5)
            "cs_target": 25.0,  # ASSUMPTION
            "penalty_power": 2.0,  # ASSUMPTION: convex ramp so penalties start gently once CS > cs_start
            "ema": 0.99,  # ASSUMPTION
            "window_range_s": (20.0, 10.0),  # ASSUMPTION start; 10 s final value from [V]
        },
    )


##
# Environment
##


@configclass
class GoalDexTeacherEnvCfg(ManagerBasedRLEnvCfg):
    # [G] Table 9: 24576 envs. replicate_physics=False is required for per-env object assets/scales.
    scene: InHandSceneCfg = InHandSceneCfg(num_envs=24576, env_spacing=0.75, replicate_physics=False)
    viewer = ViewerCfg(eye=(-0.35, 0.0, 0.85), lookat=(0.1, 0.0, 0.5), origin_type="env", env_index=0)
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physx=PhysxCfg(  # [R]
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_contact_count=2**22,
            gpu_max_rigid_patch_count=2**23,
            gpu_collision_stack_size=2**26,
            enable_ccd=False,
        ),
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        # ASSUMPTION: sim at 120 Hz, decimation 4 -> 30 Hz policy (deployment rate, [G] App. B.4)
        self.decimation = 4
        self.sim.render_interval = self.decimation
        # ASSUMPTION: long episodes; the effective horizon is set by the success window and the 50-success cap
        self.episode_length_s = 150.0


@configclass
class GoalDexTeacherEnvCfg_PLAY(GoalDexTeacherEnvCfg):
    """Evaluation config ([G] Sec. 4): 64 envs, success threshold 0.4 rad, no 50-success cap, no curriculum
    (curriculum quantities fixed at their final values)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False
        self.terminations.max_consecutive_success = None
        self.episode_length_s = 3600.0
        self.commands.object_pose.success_threshold = 0.4
        self.commands.object_pose.success_window_s = 10.0
        self.curriculum = None
        self.actions.joint_pos.max_delay_steps_init = self.actions.joint_pos.max_delay_steps_cap
