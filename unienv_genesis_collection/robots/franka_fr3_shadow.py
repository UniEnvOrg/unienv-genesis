"""Franka Research FR3 robot descriptor with a Shadow Dexterous Hand.

The hand (the right-hand model) is mounted by the back of its palm on the FR3 flange, its palm facing along the
flange axis (``scripts/build_fr3_shadow_mjcf.py`` builds the end effector model ``eef/shadow.xml`` from
``franka_fr3_hand/fr3_hand.xml`` and ``shadow_hand/right_hand.xml``, mujoco_menagerie ``shadow_hand``).

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 22 joints: per finger (index, middle, ring) the knuckle abduction (j4), the proximal (j3), the middle
        (j2) and the distal (j1); the little finger additionally its metacarpal (lf_j5); the thumb's opposition
        (th_j5), proximal (th_j4), hub (th_j3), middle (th_j2) and distal (th_j1). Each finger's distal joint is
        coupled to its middle joint (upstream one tendon per finger), so 18 joints are driven and 4 follow
        (:data:`COUPLINGS`; the equality constraints are in the MJCF).

The model's forearm and its two wrist joints (WRJ1 / WRJ2) are dropped: on the FR3 the arm's own wrist takes
their place (see the build script).

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 18 driven joints (:data:`HAND_JOINT_NAMES`).

MJCF source: mujoco_menagerie ``shadow_hand`` (Apache 2.0), pinned in ``shadow_hand/SOURCE.txt``.
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.shadow import (  # the hand's description, kept importable from here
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


class FrankaFR3WithShadow(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a 22-joint (18 driven) Shadow Dexterous Hand.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.shadow.part()`` on its flange.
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
        name: str = "franka_shadow",
        pos: tuple = None,
        quat: tuple = None,
        *,
        side: str = "right",
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import shadow as _hand

        self.side = side
        super().__init__(world, _hand.part(side), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs)
