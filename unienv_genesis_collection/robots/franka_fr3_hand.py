"""Franka Research FR3 robot descriptor with Franka Hand gripper.

MJCF sources (Apache 2.0):
  Arm:     https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3
  Gripper: https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.robot_node import RobotKeyframe, RobotDescriptionNode
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.arms.franka_fr3 import (  # the FR3 arm's constants, kept importable from here
    ARM_HOME_JOINT_POSITIONS,
    DROID_FRANKA_ARM_IK_VEL_LIMIT,
    DROID_FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS,
    FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS,
)

# Default home joint positions for FR3 arm (7 DOF) + Franka Hand (2 DOF, fully open)
GRIPPER_HOME_JOINT_POSITIONS = torch.tensor([0.04, 0.04])
HOME_JOINT_POSITIONS = torch.cat([ARM_HOME_JOINT_POSITIONS, GRIPPER_HOME_JOINT_POSITIONS])

# End-effector link name for IK control
EE_LINK_NAME = "hand"

# Finger link names for grasp contact detection
FINGER_PAD_LINK_NAMES = ["left_finger", "right_finger"]


# Default combined sub-controller configuration
_DEFAULT_SUB_CONTROLLERS = {
    "arm": {
        "controller_type": "eef_pose",
        "joint_indexes": list(range(7)),   # fr3_joint1 … fr3_joint7
        # Virtual EEF offset from the target_link (hand) origin to the
        # fingertip along the approach direction, centred in the open
        # direction.  This point is where grasp candidates place the EEF
        # (see base_object.list_box_gripper_grasping_candidates_local).
        #   finger base z = 0.0584 m + finger pad extent z = 0.053 m
        "target_link": LinkAttachment(
            link_name=EE_LINK_NAME, offset_pos=[0.0, 0.0, 0.1114],
        ),
        # DROID IK/controller velocity limit for the Franka arm (rad/s).
        "max_joint_pos_vel": DROID_FRANKA_ARM_IK_VEL_LIMIT,
    },
    "gripper": {
        "controller_type": "mimic_joint_position",
        "joint_indexes": [7, 8],           # finger_joint1, finger_joint2
        # Gripper action convention: -1 = fully open (0.04 m), +1 = fully closed (0.0 m)
        # Mapping applied by the mimic_joint_position controller:
        #   finger_position = action * GRIPPER_MULTIPLIER + GRIPPER_SHIFT
        "multiplier": -0.02,
        "shift": 0.02,
        "control_low": -1,
        "control_high": 1,
        "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
        # Grasp frame directions in the EEF frame (hand body frame).
        # approach_direction: axis along which the gripper approaches the
        #   object (fingertip direction); eef_offset is measured along this.
        # open_direction: axis along which the fingers separate.
        "approach_direction": [0.0, 0.0, 1.0],
        "open_direction": [0.0, 1.0, 0.0],
        "gripper_width": 0.08,    # 2 × 0.04 m max finger opening
        "gripper_depth": 0.02,    # fingertip pad depth
        "gripper_open_action": -1.0,  # action value for fully open gripper
        "gripper_close_action": 1.0,  # action value for fully closed gripper
    },
}


class FrankaFR3WithHand(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with Franka Hand gripper.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.franka_hand.part()`` on its
    flange. Sub-controllers ``"arm"`` (``eef_pose`` on the gripper's ``"eef"`` frame) and ``"gripper"``; entities
    ``name`` (the arm) and ``f"{name}_gripper"``.

    Args:
        world: GenesisWorld instance
        name: The robot's name
        pos, quat: Base pose
        **kwargs: Forwarded to :class:`FrankaFR3Assembly` (``arm=``, ``sub_controllers=``, shared controller
            options such as ``gravity_compensation=True``).
    """

    def __init__(
        self,
        world: GenesisWorld,
        name: str = "franka",
        pos: tuple = None,
        quat: tuple = None,
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import franka_hand as _hand

        super().__init__(world, _hand.part(), name=name, pos=pos, quat=quat, eef_name="gripper", **kwargs)
