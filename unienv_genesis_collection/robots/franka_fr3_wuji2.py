"""Hand controller for the bare Wuji Hand 2.2 on FR3/Tianji mounts."""
from .grasp_utils import make_is_grasping

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HAND_JOINT_NAMES = [f"thumb_{j}" for j in ("cmc_flex", "cmc_abd", "mcp", "ip")] + [
    f"{finger}_{j}" for finger in FINGERS[1:] for j in ("mcp_flex", "mcp_abd", "pip", "dip")
]
FINGER_PAD_LINK_NAMES = [f"{f}_{part}" for f in FINGERS for part in ("distal", "tip_sensor_frame")]

# Nm/rad and Nms/rad. Use firmer position tracking than the vendor's free-space
# gains for tool holds, retaining the source actuator/joint torque limits.
HAND_KP = [2.0, 1.25, 1.2, 1.0] + [3.5, 0.8, 0.9, 0.8] * 4
HAND_KD = [0.05, 0.04, 0.03, 0.025] + [0.06, 0.025, 0.025, 0.02] * 4

_DEFAULT_SUB_CONTROLLERS = {
    "hand": {
        "controller_type": "joint_position",
        "joint_names": HAND_JOINT_NAMES,
        "Kp": HAND_KP,
        "Kd": HAND_KD,
        "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
    },
}
