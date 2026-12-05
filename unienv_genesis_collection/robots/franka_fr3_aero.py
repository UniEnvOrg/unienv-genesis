"""Franka Research FR3 robot descriptor with a Tetheria Aero Hand Open.

The hand is mounted by the back of its palm on the FR3 flange, its palm facing along the flange axis
(``scripts/build_fr3_aero_mjcf.py`` builds ``franka_fr3_aero/fr3_aero.xml`` from ``franka_fr3_hand/fr3_hand.xml``
and ``tetheria_aero_hand_open/right_hand.xml``, mujoco_menagerie ``tetheria_aero_hand_open``).

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 16 joints: per finger (index, middle, ring, pinky) MCP flexion, PIP and DIP; the thumb's abduction, CMC
        flexion, MCP and IP. The four DIPs follow their PIP and the thumb's IP follows its MCP (upstream one
        tendon per finger; the equality constraints are in the MJCF), so 11 joints are driven
        (:data:`HAND_JOINT_NAMES`).

Upstream the hand is driven through six flexor tendons on their lengths plus one joint; Genesis ignores MJCF
tendons, so the build script gives each driven joint its own position actuator instead.

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 11 driven joints.

MJCF source: mujoco_menagerie ``tetheria_aero_hand_open`` (Apache 2.0), pinned in
``tetheria_aero_hand_open/SOURCE.txt``.
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.aero import (  # the hand's description, kept importable from here
    FINGERS,
    HAND_JOINT_NAMES,
    PALM_LINK_NAME,
    FINGER_PAD_LINK_NAMES,
    _KP,
    HAND_KP,
    HAND_KD,
    HAND_HOME_JOINT_POSITIONS,
    COUPLINGS,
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


class FrankaFR3WithAero(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a 16-joint (11 driven) Tetheria Aero Hand Open.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.aero.part()`` on its flange.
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
        name: str = "franka_aero",
        pos: tuple = None,
        quat: tuple = None,
        *,
        side: str = "right",
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import aero as _hand

        self.side = side
        super().__init__(world, _hand.part(side), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs)
