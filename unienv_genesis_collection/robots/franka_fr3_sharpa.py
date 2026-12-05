"""Franka Research FR3 robot descriptor with a Sharpa Wave hand.

The hand (left- or right-hand model) is mounted by the back of its palm on the FR3 flange, its palm facing along the
flange axis (``scripts/build_fr3_sharpa_mjcf.py`` builds ``franka_fr3_sharpa/fr3_sharpa_<side>.xml`` from
``franka_fr3_hand/fr3_hand.xml`` and ``sharpa_wave/<side>_hand.xml``). A bimanual setup is two of these nodes.

DOF summary (qpos order):
  Arm:  7 revolute joints (fr3_joint1 .. fr3_joint7)
  Hand: 22 joints, each driven: the thumb's CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP; the index / middle / ring finger's
        MCP_FE (flexion), MCP_AA (side), PIP, DIP; the pinky's CMC, then the same four.

Default ``"combined"`` controller:
  - ``"arm"``:  ``eef_pose`` (IK) on the hand's ``palm`` frame (+x out of the palm, +z along the fingers).
  - ``"hand"``: ``joint_position``, the 22 joints (:data:`~unienv_genesis_collection.robots.hands.sharpa.HAND_JOINT_NAMES`), the model's position gains.

Visual fidelity: ``visual_fidelity="high"`` draws the hand with Sharpa's textured high-fidelity meshes (the variant
``eef/sharpa_hifi_<side>.xml`` that ``scripts/build_sharpa_hifi_mjcf.py`` builds locally). Physics always uses the
standard model: links, joints, collision geoms and mass properties are the same in both, so only what cameras see
differs.

MJCF sources: mujoco_menagerie ``franka_fr3`` and ``sharpa_wave`` (both Apache 2.0); the high-fidelity visuals are from
sharpa-robotics/sharpa-urdf-usd-xml (Apache 2.0).
"""

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly


class FrankaFR3WithSharpa(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with a 22-DOF Sharpa Wave hand.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.sharpa.part()`` on its flange.
    Sub-controllers ``"arm"`` (``eef_pose`` on the hand's ``"eef"`` frame) and ``"hand"``; entities ``name`` (the arm)
    and ``f"{name}_hand"``.

    Args:
        world: GenesisWorld instance
        side: ``"right"`` or ``"left"``: which hand.
        visual_fidelity: ``"low"`` or ``"high"`` (Sharpa's textured meshes, built locally; the same physics).
        name: The robot's name
        pos, quat: Base pose
        **kwargs: Forwarded to :class:`FrankaFR3Assembly` (``arm=``, ``sub_controllers=``, shared controller
            options such as ``gravity_compensation=True``).
    """

    def __init__(
        self,
        world: GenesisWorld,
        side: str = "right",
        name: str = "franka_sharpa",
        pos: tuple = None,
        quat: tuple = None,
        *,
        visual_fidelity: str = "low",
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import sharpa as _hand

        self.side = side
        self.visual_fidelity = visual_fidelity
        super().__init__(
            world, _hand.part(side, visual_fidelity), name=name, pos=pos, quat=quat, eef_name="hand", **kwargs
        )
