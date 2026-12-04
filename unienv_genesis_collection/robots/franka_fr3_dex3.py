"""Unitree Dex3-1 hand controller, shared by the two Tianji mounts."""

from .grasp_utils import make_is_grasping

FINGERS = ("thumb", "index", "middle")
HAND_JOINT_NAMES = [f"{finger}_{i}" for finger, count in zip(FINGERS, (3, 2, 2)) for i in range(count)]
FINGER_PAD_LINK_NAMES = [f"{finger}_distal" for finger in FINGERS]

# Position control in Nm/rad and Nms/rad. The original URDF effort limits
# (2.45 Nm at the thumb swivel, 1.4 Nm elsewhere) are applied by the model.
_DEFAULT_SUB_CONTROLLERS = {
    "hand": {
        "controller_type": "joint_position",
        "joint_names": HAND_JOINT_NAMES,
        "Kp": [4.0, 4.0, 3.0, 5.0, 3.0, 5.0, 3.0],
        "Kd": [0.10, 0.08, 0.05, 0.08, 0.05, 0.08, 0.05],
        "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
    },
}
