"""Tianji Marvin dual-arm robot with its Wuji 5-finger dexterous hands.

The robot is :class:`~unienv_genesis_collection.robots.arms.tianji_marvin.TianjiMarvin` with ``hand="wuji"``: the two
7-DOF arms (rate-limited to 0.2 rad/s like the real hardware adaptor) and on each wrist the Tianji's own Wuji hand, 5
fingers x 4 position-actuated joints, as in the Tianji model. Each hand is an entity of its own (``<name>_left_hand``
/ ``<name>_right_hand``), so its joints and links have no side prefix (``finger1_joint1``, ``finger1_link2``).

Default sub-controllers:
  - ``"left_arm"`` / ``"right_arm"``: ``eef_pose`` targeting the hand's ``wuji_palm`` body frame (resolved to
    ``Link7`` plus the palm's fixed offset).
  - ``"left_hand"`` / ``"right_hand"``: ``joint_position`` on the 20 finger joints (the model's actuator gains).

MJCF source:
  cornell-grill/sim_infra: assets/robots/tianji_marvin_ccs_696
  (arm: tianji_marvin_ccs_696; hand meshes: ../wuji_hand)
"""

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.tianji_marvin import (
    ARM_HOME,
    ARM_JOINT_NAMES,
    MAX_JOINT_POS_VEL,
    MIN_JOINT_POS_DELTA_PER_STEP,
    WRIST_LINK,
    WUJI_JOINT_NAMES as HAND_JOINT_NAMES,
    WUJI_PAD_LINK_NAMES as FINGER_PAD_LINK_NAMES,
    TianjiMarvin,
    default_sub_controllers,
)

__all__ = [
    "TianjiMarvinWuji", "HAND_JOINT_NAMES", "FINGER_PAD_LINK_NAMES", "MAX_JOINT_POS_VEL", "MIN_JOINT_POS_DELTA_PER_STEP",
    "LEFT_EE_LINK_NAME", "RIGHT_EE_LINK_NAME", "LEFT_ARM_JOINT_NAMES", "RIGHT_ARM_JOINT_NAMES", "LEFT_HAND_JOINT_NAMES",
    "RIGHT_HAND_JOINT_NAMES", "LEFT_FINGER_PAD_LINK_NAMES", "RIGHT_FINGER_PAD_LINK_NAMES",
]

LEFT_EE_LINK_NAME, RIGHT_EE_LINK_NAME = WRIST_LINK["left"], WRIST_LINK["right"]
LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES = ARM_JOINT_NAMES["left"], ARM_JOINT_NAMES["right"]
#: Each hand is its own entity: both sides' joints and pad links have the same names.
LEFT_HAND_JOINT_NAMES = RIGHT_HAND_JOINT_NAMES = HAND_JOINT_NAMES
LEFT_FINGER_PAD_LINK_NAMES = RIGHT_FINGER_PAD_LINK_NAMES = FINGER_PAD_LINK_NAMES
_ARM_HOME_LEFT, _ARM_HOME_RIGHT = ARM_HOME["left"], ARM_HOME["right"]
_DEFAULT_SUB_CONTROLLERS = default_sub_controllers("wuji")


class TianjiMarvinWuji(TianjiMarvin):
    """Tianji Marvin 14-DOF dual-arm robot with its Wuji 5-finger hands (see the module docstring).

    Args:
        world: GenesisWorld instance
        name: The robot's name
        pos, quat: Base pose
        **kwargs: Forwarded to :class:`TianjiMarvin` (``sub_controllers=...``, shared controller options).

    Example::

        robot = TianjiMarvinWuji(world, name="tianji")
        # actions: {"left_arm": <eef pose>, "right_arm": <eef pose>,
        #           "left_hand": <20 joint positions>, "right_hand": <20 joint positions>}
    """

    def __init__(self, world: GenesisWorld, name: str = "tianji", pos: tuple = None, quat: tuple = None, **kwargs):
        super().__init__(world, "wuji", name=name, pos=pos, quat=quat, **kwargs)
