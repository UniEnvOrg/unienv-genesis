"""Franka Research FR3 robot descriptor with a LEAP Hand (first generation).

The hand is mounted by the back of its palm on the FR3 flange, its palm facing along the flange axis
(``scripts/build_fr3_leap_v1_mjcf.py`` builds the end effector model ``eef/leap_v1.xml`` from
``franka_fr3_hand/fr3_hand.xml`` and ``leap_hand/right_hand.xml``, mujoco_menagerie ``leap_hand``). This is the
first-generation LEAP Hand: :mod:`unienv_genesis_collection.robots.franka_fr3_leap` is the v2 Adv hand.

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 16 joints, each driven: per finger (index ``if``, middle ``mf``, ring ``rf``) the MCP flexion (``mcp``),
        the abduction (``rot``), the PIP and the DIP; the thumb's ``cmc``, ``axl``, ``mcp`` and ``ipl``. There are
        no coupled joints (the v2 Adv hand's PIP/DIP tendon coupling is not in this model).

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 16 joints (:data:`~unienv_genesis_collection.robots.hands.leap_v1.HAND_JOINT_NAMES`), with the model's own 3 N m / rad
    gains (they hold a ~0.3 kg object).

MJCF source: mujoco_menagerie ``leap_hand`` (MIT), pinned in ``leap_hand/SOURCE.txt``.
"""

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly


class FrankaFR3WithLeapV1(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a 16-DOF LEAP Hand (v1).

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.leap_v1.part()`` on its flange.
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
        name: str = "franka_leap_v1",
        pos: tuple = None,
        quat: tuple = None,
        *,
        side: str = "right",
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import leap_v1 as _hand

        self.side = side
        super().__init__(world, _hand.part(side), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs)
