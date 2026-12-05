"""The Unitree Dex3-1 hand as an end effector part, and its description (shared by its FR3 and Tianji mounts).

``part(side)`` is the hand alone (``eef/dex3_<side>.xml``, built by ``scripts/build_fr3_dex3_mjcf.py``).
"""

from unienv_genesis.nodes.entities.robot_assembly_node import PartFrame, RobotPart
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.hands import check_side, eef_part

FINGERS = ("thumb", "index", "middle")
HAND_JOINT_NAMES = [f"{finger}_{i}" for finger, count in zip(FINGERS, (3, 2, 2)) for i in range(count)]
FINGER_PAD_LINK_NAMES = [f"{finger}_distal" for finger in FINGERS]

# Position control in Nm/rad and Nms/rad. The original URDF effort limits
# (2.45 Nm at the thumb swivel, 1.4 Nm elsewhere) are applied by the model.
HAND_SUB_CONTROLLER = {
    "controller_type": "joint_position",
    "joint_names": HAND_JOINT_NAMES,
    "Kp": [4.0, 4.0, 3.0, 5.0, 3.0, 5.0, 3.0],
    "Kd": [0.10, 0.08, 0.05, 0.08, 0.05, 0.08, 0.05],
    "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
}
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
        joint_names=HAND_JOINT_NAMES,
        eef_frame=PartFrame(PALM_LINK_NAME),
    )
