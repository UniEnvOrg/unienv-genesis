"""Franka Research FR3 robot descriptor with Franka Hand gripper.

MJCF sources (Apache 2.0):
  Arm:     https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3
  Gripper: https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda
"""

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly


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
