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
  - ``"hand"``: ``joint_position``, the 22 joints (:data:`HAND_JOINT_NAMES`), the model's position gains.

Visual fidelity: ``visual_fidelity="high"`` draws the hand with Sharpa's textured high-fidelity meshes (the variant
``scripts/build_sharpa_hifi_mjcf.py`` builds). Physics always uses the standard model: links, joints, collision geoms
and mass properties are the same in both, so only what cameras see differs.

MJCF sources: mujoco_menagerie ``franka_fr3`` and ``sharpa_wave`` (both Apache 2.0); the high-fidelity visuals are from
sharpa-robotics/sharpa-urdf-usd-xml (Apache 2.0).
"""

import torch

from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.entity_controllers import CONTROL_MODE_T
from unienv_genesis.nodes.entities.robot_node import RobotDescriptionNode, RobotKeyframe
from unienv_genesis.options.attach_option import LinkAttachment
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.franka_fr3_hand import ARM_HOME_JOINT_POSITIONS, DROID_FRANKA_ARM_IK_VEL_LIMIT
from unienv_genesis_collection.robots.hands.sharpa import (  # the hand's description, kept importable from here
    _FINGER_JOINTS,
    HAND_JOINT_NAMES,
    PALM_LINK_NAME,
    FINGER_PAD_LINK_NAMES,
    _KP,
    HAND_KP,
    HAND_KD,
    HAND_HOME_JOINT_POSITIONS,
    HAND_SUB_CONTROLLER,
)
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
#: How a Sharpa hand is drawn: ``"low"``, the simplified model's meshes, or ``"high"``, Sharpa's textured meshes.
VISUAL_FIDELITIES = ("low", "high")


def sharpa_description_file(directory: str, stem: str, visual_fidelity: str = "low") -> str:
    """The MJCF ``robots/<directory>/<stem>.xml`` of a model that carries a Sharpa hand, at a visual fidelity.

    ``"high"`` is the variant ``scripts/build_sharpa_hifi_mjcf.py`` writes beside it (``<stem>_hifi.xml``): the same
    links, joints, collision geoms and mass properties, drawn with Sharpa's textured high-fidelity meshes. It is built
    locally, not downloaded.
    """
    if visual_fidelity not in VISUAL_FIDELITIES:
        raise ValueError(f"visual_fidelity must be one of {VISUAL_FIDELITIES}, got {visual_fidelity!r}")
    if visual_fidelity == "low":
        return str(get_asset_path("robots", directory, f"{stem}.xml"))
    try:
        return str(get_asset_path("robots", directory, f"{stem}_hifi.xml", download=False))
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e} The high-fidelity Sharpa visuals are built locally: run "
            "`python scripts/build_sharpa_hifi_mjcf.py --source <checkout of sharpa-robotics/sharpa-urdf-usd-xml>`."
        ) from None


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


class FrankaFR3WithSharpa(RobotDescriptionNode):
    """Franka Research FR3 7-DOF arm with a 22-DOF Sharpa Wave hand.

    Args:
        world: GenesisWorld instance
        side: ``"left"`` or ``"right"``: which hand model is mounted.
        name: Name for the robot entity
        pos: Base position (x, y, z)
        quat: Base orientation quaternion (w, x, y, z)
        controller_type: Controller mode. Defaults to ``"combined"``.
        visual_fidelity: ``"low"`` (default) or ``"high"``: how the hand is drawn (see the module docstring). The
            physics is the same in both.
        **controller_kwargs: Forwarded to the controller; ``sub_controllers=...`` overrides the defaults.
    """

    keyframes = {"reset": RobotKeyframe(joint_position=HOME_JOINT_POSITIONS, joint_names=ARM_JOINT_NAMES + HAND_JOINT_NAMES)}

    def __init__(
        self,
        world: GenesisWorld,
        side: str = "right",
        name: str = "franka_sharpa",
        pos: tuple = None,
        quat: tuple = None,
        controller_type: CONTROL_MODE_T = "combined",
        *,
        visual_fidelity: str = "low",
        **controller_kwargs,
    ):
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if controller_type == "combined" and "sub_controllers" not in controller_kwargs:
            controller_kwargs["sub_controllers"] = _DEFAULT_SUB_CONTROLLERS
        self.side = side
        self.visual_fidelity = visual_fidelity
        super().__init__(
            world=world,
            description_file=sharpa_description_file("franka_fr3_sharpa", f"fr3_sharpa_{side}", visual_fidelity),
            name=name,
            keyframes=self.keyframes,
            fix_root=True,
            pos=pos,
            quat=quat,
            controller_type=controller_type,
            **controller_kwargs,
        )
