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
  - ``"hand"``: ``joint_position``, the 17 driven joints (:data:`~unienv_genesis_collection.robots.hands.leap.HAND_JOINT_NAMES`).
"""

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly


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
