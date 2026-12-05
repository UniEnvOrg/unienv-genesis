"""Franka Research FR3 robot descriptor with the UMI gripper.

The gripper is mounted on its own base plate's rear face on the FR3 flange, its fingers pointing along the flange
axis (``scripts/build_fr3_umi_mjcf.py`` builds ``franka_fr3_umi/fr3_umi.xml`` from ``franka_fr3_hand/fr3_hand.xml``
and ``umi_gripper/umi_gripper.xml``, mujoco_menagerie ``umi_gripper``).

The gripper is the hand-held UMI rig made rigid: its upstream six base joints (the human hand's compliance) and
its two fingers' tendon coupling are removed; the two fingers slide on the rail and are driven with one command,
like the FR3 + Robotiq 2F-85.

DOF summary (qpos order):
  Arm:     7 revolute joints (fr3_joint1 .. fr3_joint7)
  Gripper: 2 prismatic joints (left_finger_joint, right_finger_joint), 0 to 50 mm each; 0 is fully open (an
           83 mm gap between the finger plates), 42 mm per finger is closed.

Default ``"combined"`` controller:
  - ``"arm"``:     ``eef_pose`` (IK) on the gripper's ``palm`` frame, the grasp centre between the fingertips
    (+z along the approach direction, +y along the closing direction).
  - ``"gripper"``: ``mimic_joint_position`` (one scalar); ``-1`` opens, ``+1`` closes.

MJCF source: mujoco_menagerie ``umi_gripper`` (MIT), pinned in ``umi_gripper/SOURCE.txt``.
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.umi import (  # the gripper's description, kept importable from here
    PALM_LINK_NAME,
    GRIPPER_DRIVER_NAMES,
    GRIPPER_PAD_LINK_NAMES,
    COUPLINGS,
    CLOSED,
    GRIPPER_HOME_JOINT_POSITIONS,
    GRIPPER_SUB_CONTROLLER,
)
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
HOME_JOINT_POSITIONS = torch.cat([ARM_HOME_JOINT_POSITIONS, GRIPPER_HOME_JOINT_POSITIONS])

_DEFAULT_SUB_CONTROLLERS = {
    "arm": {
        "controller_type": "eef_pose",
        "joint_names": ARM_JOINT_NAMES,
        "target_link": LinkAttachment(link_name=PALM_LINK_NAME),
        "max_joint_pos_vel": DROID_FRANKA_ARM_IK_VEL_LIMIT,
    },
    "gripper": GRIPPER_SUB_CONTROLLER,
}


class FrankaFR3WithUmi(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with the UMI gripper (2 driven finger joints).

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.umi.part()`` on its flange.
    Sub-controllers ``"arm"`` (``eef_pose`` on the gripper's ``"eef"`` frame) and ``"gripper"``; entities ``name`` (the
    arm) and ``f"{name}_gripper"``.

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
        name: str = "franka_umi",
        pos: tuple = None,
        quat: tuple = None,
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import umi as _hand

        super().__init__(world, _hand.part(), name=name, pos=pos, quat=quat, eef_name="gripper", **kwargs)
