"""The Wuji Hand 2.2 as an end effector part, and its description (shared by its FR3 and Tianji mounts).

``part(side)`` is the hand alone (``eef/wuji2_<side>.xml``, built by ``scripts/build_fr3_wuji2_mjcf.py``).
"""

from unienv_genesis.nodes.entities.robot_assembly_node import PartFrame, RobotPart
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.hands import check_side, eef_part

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_JOINT_NAMES = [f"thumb_{j}" for j in ("cmc_flex", "cmc_abd", "mcp", "ip")] + [
    f"{finger}_{j}" for finger in FINGERS[1:] for j in ("mcp_flex", "mcp_abd", "pip", "dip")
]
FINGER_PAD_LINK_NAMES = [f"{f}_{part}" for f in FINGERS for part in ("distal", "tip_sensor_frame")]

# Nm/rad and Nms/rad. Use firmer position tracking than the vendor's free-space
# gains for tool holds, retaining the source actuator/joint torque limits.
HAND_KP = [2.0, 1.25, 1.2, 1.0] + [3.5, 0.8, 0.9, 0.8] * 4
HAND_KD = [0.05, 0.04, 0.03, 0.025] + [0.06, 0.025, 0.025, 0.02] * 4

HAND_SUB_CONTROLLER = {
    "controller_type": "joint_position",
    "joint_names": HAND_JOINT_NAMES,
    "Kp": HAND_KP,
    "Kd": HAND_KD,
    "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
}
PALM_LINK_NAME = "palm"


def part(side: str = "right") -> RobotPart:
    """The Wuji Hand 2.2 alone: ``eef/wuji2_<side>.xml``.

    Sub-controller ``"hand"``, reset to the model's home; frame ``"eef"`` (:data:`PALM_LINK_NAME`) is what the arm's
    end-effector controller targets.
    """
    return eef_part(
        f"wuji2_{check_side(side)}",
        {"hand": HAND_SUB_CONTROLLER},
        home="model",
        joint_names=HAND_JOINT_NAMES,
        eef_frame=PartFrame(PALM_LINK_NAME),
    )
