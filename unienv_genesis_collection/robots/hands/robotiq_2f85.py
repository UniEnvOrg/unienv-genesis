"""The Robotiq 2F-85 gripper as an end effector part, and its description.

``part()`` is the gripper alone (``eef/robotiq_2f85.xml``), cut out of
``franka_fr3_robotiq_2f85/fr3_robotiq_2f85.xml`` (mujoco_menagerie ``franka_fr3`` and ``robotiq_2f85_v4``) by
``scripts/build_eef_mjcf.py``.

Gripper action convention: -1 fully open (driver joints at 0 rad), +1 fully closed (0.9 rad).
"""

import torch

from unienv_genesis.nodes.entities.robot_assembly_node import PartFrame, RobotPart
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.hands import eef_part

#: The Robotiq base, at the FR3 flange origin and turned 90 degrees about its z axis: the arm's EEF is the flange
#: (same origin and tool z axis).
#: WARNING: this rotation is wrong. On the real DROID robot the gripper is turned +135 degrees about the flange z axis
#: (finger opening axis along fr3_link7 +/-Y), not +90; this model's fingers are 45 degrees off DROID. Left unchanged
#: on purpose for legacy reproducibility; the wrist camera pose is relative to the gripper and stays valid. The
#: corrected mount is in unienv-sim's robots/assembled/fr3__robotiq_2f85 (0.2.0+).
EE_LINK_NAME = "g_base"
#: The gripper tip (between the fingertips, centred in the open direction) in the EEF (``g_base``) frame: 0.159 m along
#: the approach axis (Robotiq base to fingertip, mujoco_menagerie CAD). Grasp candidates place this point (see
#: ``base_object.list_box_gripper_grasping_candidates_local``); the reference policies read it from the gripper
#: sub-controller's ``eef_tip_offset``.
GRIPPER_TIP_OFFSET = [0.0, 0.0, 0.159]
GRIPPER_DRIVER_NAMES = ["g_left_driver_joint", "g_right_driver_joint"]
#: Pad links for grasp contact detection.
GRIPPER_PAD_LINK_NAMES = ["g_left_pad", "g_right_pad"]
#: The arm gains this gripper was tuned with (the mujoco_menagerie FR3 values), given to the arm through
#: ``RobotPart.parent_overrides``.
ARM_OVERRIDES = {
    "Kp": torch.tensor([4500, 4500, 3500, 3500, 2000, 2000, 2000], dtype=torch.float32),
    "Kd": torch.tensor([450, 450, 350, 350, 200, 200, 200], dtype=torch.float32),
}

GRIPPER_SUB_CONTROLLER = {
    "controller_type": "mimic_joint_position",
    "joint_names": GRIPPER_DRIVER_NAMES,
    "Kp": 100.0,
    "Kd": 10.0,
    # driver position = action * multiplier + shift: -1 -> 0 (open), +1 -> 0.9 rad (closed)
    "multiplier": 0.45,
    "shift": 0.45,
    "control_low": -1,
    "control_high": 1,
    "is_grasping_fn": make_is_grasping(GRIPPER_PAD_LINK_NAMES),
    # Grasp frame directions in the EEF frame (g_base body frame). approach_direction: the axis the gripper approaches
    # the object along (the fingertip direction; the tip offset is measured along it); open_direction: the axis the
    # fingers separate along.
    "approach_direction": [0.0, 0.0, 1.0],
    "open_direction": [1.0, 0.0, 0.0],
    "gripper_width": 0.085,
    "gripper_depth": 0.035,
    "gripper_open_action": -1.0,
    "gripper_close_action": 1.0,
    # The gripper tip in the arm EEF (flange) frame.
    "eef_tip_offset": GRIPPER_TIP_OFFSET,
}


def part() -> RobotPart:
    """The Robotiq 2F-85 alone: ``eef/robotiq_2f85.xml``.

    Sub-controller ``"gripper"``, reset with every joint at 0; frame ``"eef"`` (``g_base``, the flange) is what the
    arm's end-effector controller targets, with the arm gains :data:`ARM_OVERRIDES`.
    """
    return eef_part(
        "robotiq_2f85",
        {"gripper": GRIPPER_SUB_CONTROLLER},
        eef_frame=PartFrame(EE_LINK_NAME),
        parent_overrides={"arm": ARM_OVERRIDES},
    )
