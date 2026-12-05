"""Franka Research FR3 robot descriptor with a LEAP Hand v2 Adv.

The hand (left- or right-hand model) is mounted on the back of the hand on the FR3 flange, its palm facing along the
flange axis (``scripts/build_fr3_leap_mjcf.py`` builds ``franka_fr3_leap/fr3_leap_<side>.xml`` from
``franka_fr3_hand/fr3_hand.xml`` and the upstream LEAP Hand v2 Adv URDF, whose repository has no license file: see
``leap_v2_adv/SOURCE.txt`` in the assets). A bimanual setup is two of these nodes.

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 21 joints: per finger (index, middle, ring, pinky) mcpf (flexion), mcps (side), pip, dip; the thumb's
        thumb_mcpf, thumb_mcps, thumb_ip; the palm folds palm_4_finger, palm_thumb. Each finger's dip follows its
        pip (an equality constraint: one tendon on the hardware), so 17 joints are driven.

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 17 driven joints (:data:`HAND_JOINT_NAMES`).
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.leap import (  # the hand's description, kept importable from here
    FINGERS,
    HAND_JOINT_NAMES,
    PALM_LINK_NAME,
    FINGER_PAD_LINK_NAMES,
    HAND_KP,
    HAND_KD,
    HAND_HOME_JOINT_POSITIONS,
    HAND_SUB_CONTROLLER,
)
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
HOME_JOINT_POSITIONS = torch.cat([ARM_HOME_JOINT_POSITIONS, HAND_HOME_JOINT_POSITIONS])

_DEFAULT_SUB_CONTROLLERS = {
    "arm": {
        "controller_type": "eef_pose",
        "joint_names": ARM_JOINT_NAMES,
        "target_link": LinkAttachment(link_name=PALM_LINK_NAME),
        "max_joint_pos_vel": DROID_FRANKA_ARM_IK_VEL_LIMIT,
    },
    "hand": HAND_SUB_CONTROLLER,
}


class FrankaFR3WithLeap(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a LEAP Hand v2 Adv (21 joints, 17 driven).

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.leap.part()`` on its flange.
    Sub-controllers ``"arm"`` (``eef_pose`` on the hand's ``"eef"`` frame) and ``"hand"``; entities ``name`` (the arm)
    and ``f"{name}_hand"``.

    Args:
        world: GenesisWorld instance
        side: ``"right"`` or ``"left"``: which hand.
        name: The robot's name
        pos, quat: Base pose
        **kwargs: Forwarded to :class:`FrankaFR3Assembly` (``arm=``, ``sub_controllers=``, shared controller
            options such as ``gravity_compensation=True``).
    """

    def __init__(
        self,
        world: GenesisWorld,
        side: str = "right",
        name: str = "franka_leap",
        pos: tuple = None,
        quat: tuple = None,
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import leap as _hand

        self.side = side
        super().__init__(world, _hand.part(side), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs)
