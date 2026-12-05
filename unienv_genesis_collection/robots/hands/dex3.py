"""The Unitree Dex3-1 hand as an end effector part.

Its controller stays in ``robots.franka_fr3_dex3`` (shared by its FR3 and Tianji mounts); ``part(side)`` is the hand alone,
cut out of the merged FR3 model ``franka_fr3_dex3/fr3_dex3_<side>.xml`` by ``scripts/build_eef_mjcf.py``.
"""

from unienv_genesis.nodes.entities.robot_assembly_node import PartFrame, RobotPart
from unienv_genesis_collection.robots import franka_fr3_dex3 as _fr3
from unienv_genesis_collection.robots.hands import check_side, eef_part

HAND_SUB_CONTROLLER = _fr3._DEFAULT_SUB_CONTROLLERS["hand"]
PALM_LINK_NAME = "palm"


def part(side: str = "right") -> RobotPart:
    """The Unitree Dex3-1 hand alone: ``eef/dex3_<side>.xml``.

    Sub-controller ``"hand"``, reset to the model's home; frame ``"eef"`` (:data:`PALM_LINK_NAME`) is what the arm's
    end-effector controller targets.
    """
    return eef_part(
        f"dex3_{check_side(side)}",
        {"hand": HAND_SUB_CONTROLLER},
        home="model",
        joint_names=_fr3.HAND_JOINT_NAMES,
        eef_frame=PartFrame(PALM_LINK_NAME),
    )
