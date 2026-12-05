"""Franka Research FR3 robot descriptor with a Shadow DEX-EE three-finger hand.

The hand is mounted by the back of its palm on the FR3 flange, its palm facing along the flange axis
(``scripts/build_fr3_dexee_mjcf.py`` builds ``franka_fr3_dexee/fr3_dexee.xml`` from ``franka_fr3_hand/fr3_hand.xml``
and ``shadow_dexee/shadow_dexee.xml``, mujoco_menagerie ``shadow_dexee``).

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 12 joints, each driven: per finger (f0, f1, f2) J0 (abduction), J1, J2, J3. F0 opposes F1 and F2, so F0
        curls with positive J1 and the other two with negative J1. No coupled joints.

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 12 joints (:data:`HAND_JOINT_NAMES`).

Gains: the model drives its joints through the ``mujoco.pid`` plugin (which Genesis does not implement); the build
script turns those into position actuators with the plugin's own ``kp`` / ``kd`` (2.8 / 0.03, 2.5 / 0.02, 1.1 /
0.01, 0.6 / 0.008 per joint), which is what :data:`HAND_KP` / :data:`HAND_KD` repeat here.

MJCF source: mujoco_menagerie ``shadow_dexee`` (Apache 2.0), pinned in ``shadow_dexee/SOURCE.txt``.
"""

import torch

from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.dexee import (  # the hand's description, kept importable from here
    FINGERS,
    HAND_JOINT_NAMES,
    PALM_LINK_NAME,
    FINGER_PAD_LINK_NAMES,
    _KP,
    _KD,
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


class FrankaFR3WithDexee(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a 12-DOF Shadow DEX-EE hand.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.dexee.part()`` on its flange.
    Sub-controllers ``"arm"`` (``eef_pose`` on the hand's ``"eef"`` frame) and ``"hand"``; entities ``name`` (the arm)
    and ``f"{name}_hand"``.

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
        name: str = "franka_dexee",
        pos: tuple = None,
        quat: tuple = None,
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import dexee as _hand

        super().__init__(world, _hand.part(), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs)
