"""The Franka Hand (parallel gripper) as an end effector part, and its description.

``part()`` is the gripper alone (``eef/hand.xml``), cut out of ``franka_fr3_hand/fr3_hand.xml`` (mujoco_menagerie
``franka_fr3`` with ``franka_emika_panda``'s hand) by ``scripts/build_eef_mjcf.py``.

Gripper action convention: -1 fully open (both fingers at 0.04 m), +1 fully closed (0.0 m).
"""

import torch

from unienv_genesis.nodes.entities.robot_assembly_node import PartFrame, RobotPart
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.hands import eef_part

GRIPPER_JOINT_NAMES = ["finger_joint1", "finger_joint2"]
#: Fully open.
GRIPPER_HOME_JOINT_POSITIONS = torch.tensor([0.04, 0.04])
#: The hand body, the frame the arm's end-effector controller is offset from.
EE_LINK_NAME = "hand"
#: Finger links for grasp contact detection.
FINGER_PAD_LINK_NAMES = ["left_finger", "right_finger"]
#: The arm's EEF: the fingertip point, along the approach direction from the hand body, centred in the open
#: direction (finger base z = 0.0584 m + finger pad extent z = 0.053 m). This point is where grasp candidates place
#: the EEF (see ``base_object.list_box_gripper_grasping_candidates_local``).
EEF_FRAME = PartFrame(EE_LINK_NAME, pos=(0.0, 0.0, 0.1114))

GRIPPER_SUB_CONTROLLER = {
    "controller_type": "mimic_joint_position",
    "joint_names": GRIPPER_JOINT_NAMES,
    # finger_position = action * multiplier + shift: -1 -> 0.04 m (open), +1 -> 0.0 m (closed)
    "multiplier": -0.02,
    "shift": 0.02,
    "control_low": -1,
    "control_high": 1,
    "is_grasping_fn": make_is_grasping(FINGER_PAD_LINK_NAMES),
    # Grasp frame directions in the EEF frame (hand body frame). approach_direction: the axis the gripper approaches
    # the object along (the fingertip direction; the EEF offset is measured along it); open_direction: the axis the
    # fingers separate along.
    "approach_direction": [0.0, 0.0, 1.0],
    "open_direction": [0.0, 1.0, 0.0],
    "gripper_width": 0.08,    # 2 x 0.04 m max finger opening
    "gripper_depth": 0.02,    # fingertip pad depth
    "gripper_open_action": -1.0,
    "gripper_close_action": 1.0,
}


def part() -> RobotPart:
    """The Franka Hand alone: ``eef/hand.xml``.

    Sub-controller ``"gripper"``, reset fully open; frame ``"eef"`` (:data:`EEF_FRAME`) is what the arm's
    end-effector controller targets.
    """
    return eef_part(
        "hand",
        {"gripper": GRIPPER_SUB_CONTROLLER},
        home=GRIPPER_HOME_JOINT_POSITIONS,
        joint_names=GRIPPER_JOINT_NAMES,
        eef_frame=EEF_FRAME,
    )
