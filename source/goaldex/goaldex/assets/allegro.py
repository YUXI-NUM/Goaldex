# Adapted from ViserDex `viserdex/assets/allegro.py` (BSD-3-Clause, ETH Zurich RSL / Isaac Lab Project Developers).
"""Allegro Hand (Biotac variant, right hand) as used by ViserDex [2] / GoalDex.

Actuator values are the system-identified ones shipped with the ViserDex repo ([R]); [V] App. B-A2 states that
they come from system identification and are randomized around these values at every reset.
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .objects import GOALDEX_DATA_DIR

# Body names verified against the Biotac USD with `scripts/tools/inspect_usd.py`: each finger ends with
# `allegro_hand_link_XX_base` (Biotac sensor body) -> `allegro_hand_link_XX_tip`, XX in {03, 07, 11, 15}.
# Fingertip contact forces ([G] Table 8, 4x3) are read on the `_tip` links.
FINGERTIP_BODY_REGEX = "allegro_hand_link_(03|07|11|15)_tip"
# ASSUMPTION: the "fingertip friction" DR range of [V] Table XI applies to the whole Biotac pad (base + tip).
FINGERTIP_PAD_REGEX = "allegro_hand_link_(03|07|11|15)_(base|tip)"

ALLEGRO_HAND_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(GOALDEX_DATA_DIR, "usd", "AllegroHand-Biotac", "allegro_hand_right_biotac.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            enable_gyroscopic_forces=False,
            angular_damping=0.01,
            max_linear_velocity=1000.0,
            max_angular_velocity=64 / math.pi * 180.0,
            max_depenetration_velocity=1000.0,
            max_contact_impulse=1e32,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0005,
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),
        rot=(0.0, 0.7071068, 0.0, 0.7071068),  # palm-up ("horizontal") configuration, [G] Sec. 5 / [R]
        joint_pos={"^(?!thumb_joint_0).*": 0.0, "thumb_joint_0": 0.4},
    ),
    actuators={
        "fingers": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            effort_limit_sim=0.6,
            velocity_limit_sim=10.0,
            stiffness=7.0,
            damping=0.22,
            friction=0.15,
            armature=0.001,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
