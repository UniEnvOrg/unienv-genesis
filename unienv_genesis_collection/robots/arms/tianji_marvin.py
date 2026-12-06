"""The Tianji Marvin dual-arm robot (CCS 696) as robot parts, with a hand mounted on each wrist at run time.

The two 7-DOF arms come from the Tianji model (``tianji_marvin_ccs_696/tianji_marvin_CCS_real_limit_wuji.xml``)
without its Wuji hands, as two parts (``scripts/build_tianji_arms_mjcf.py``): the base with the left arm, and the right
arm, fixed on its own where it sits on the (fixed) base. Each arm and its hand are one kinematic tree, whose DOFs
Genesis needs contiguous, so :class:`TianjiMarvin` builds the parts in that order: left arm, left hand, right arm,
right hand. (The right arm is not attached to the base: Genesis's IK does not work for an entity attached below
another entity's link.)

Hands (:data:`HANDS`) are mounted inline on ``Link7`` as the Tianji carries its Wuji: ``eef/tianji_<hand>_<side>.xml``,
each cut from the merged Tianji model ``tianji_marvin_<hand>`` (``scripts/build_eef_mjcf.py``); ``"wuji"`` is the
Tianji's own Wuji hand. Each hand is an entity of its own, so its joint and link names have no side prefix.

A stand can go under the base (``stand=True``, :func:`stand_part`): an illustrative mobile pedestal down to the floor
0.870 m below the base (``tianji_marvin_stand/``, ``scripts/blender/make_tianji_stand.py``), not a model of a real stand.
It is a part fixed on the base, so it collides with the arms, the hands and the scene, but not with the base.

Default sub-controllers:
  - ``"left_arm"`` / ``"right_arm"``: ``eef_pose`` (IK) on the hand's palm frame (``palm``; the Wuji's
    ``wuji_palm``), with the arm gains and the joint-position rate cap below.
  - ``"left_hand"`` / ``"right_hand"``: the hand's own controller (per-joint position control, or a gripper's one
    command), from its FR3 description.

MJCF source: cornell-grill/sim_infra ``assets/robots/tianji_marvin_ccs_696``.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
from typing import Any, Dict, Optional

import torch

from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.entities.robot_assembly_node import (
    PartFrame,
    PartLink,
    PartMount,
    RobotAssemblyNode,
    RobotPart,
)
from unienv_genesis.nodes.entities.robot_node import RobotKeyframe
from unienv_genesis_collection.asset_path import get_asset_path
from unienv_genesis_collection.robots.grasp_utils import make_is_grasping
from unienv_genesis_collection.robots.hands import check_side, eef_part, mjcf_mount_pose

SIDES = {"left": "L", "right": "R"}
ARM_JOINT_NAMES = {side: [f"Joint{i}_{L}" for i in range(1, 8)] for side, L in SIDES.items()}
WRIST_LINK = {side: f"Link7_{L}" for side, L in SIDES.items()}
MAX_JOINT_POS_VEL = 0.2  # rad/s — sim controller cap; real arms use SDK vel_ratio/acc_ratio limits.
# Minimum per-step joint-position delta (rad) that the rate-limit clip allows
# through. Floors ``max_joint_pos_vel * dt`` so that a high physics-substep
# count (small control dt) cannot shrink the corrective PD error to zero —
# without this floor the clipped target tracks the sagging current pose and
# the sim arm drifts down under gravity instead of holding the commanded EEF
# pose. Set conservatively: only lifts the effective rate when dt is small.
MIN_JOINT_POS_DELTA_PER_STEP = 0.1
# Sim arm PD gains. The URDF defaults (Kp=[100,100,80,80,40,40,40],
# Kv=[10,10,8,8,4,4,4]) are too weak to hold the arm against gravity: a
# hold-home command sagged ~0.18 m and the rate-limit clip then tracked the
# sagging pose down. Raising both gains ~20x lets the PD hold/lift the arm
# (verified: hold sag < 0.01 m, +6 cm target tracked to ~+0.05 m, stable).
# Per-joint values follow the URDF joint order Joint1..Joint7 (shoulder->wrist),
# scaled from the defaults so the shoulder (heavier) joints get the most gain.
_ARM_KP_SCALE = 20.0
_ARM_KD_SCALE = 20.0
ARM_KP = [k * _ARM_KP_SCALE for k in (100.0, 100.0, 80.0, 80.0, 40.0, 40.0, 40.0)]
ARM_KD = [k * _ARM_KD_SCALE for k in (10.0, 10.0, 8.0, 8.0, 4.0, 4.0, 4.0)]
# Default arm home: a neutral folded pose. Joint1 is reduced from the model's (0.712) to 0.2 so the hands rest
# higher, letting the base sit closer to the tabletop without the hands penetrating it; the left arm's Joint5 sign
# is flipped (+0.356) to match the real left arm's convention.
ARM_HOME = {
    "left": [0.2, -0.963, 0.0, -0.85, 0.356, 0.0, 0.0],
    "right": [-0.2, -0.963, 0.0, -0.85, -0.356, 0.0, 0.0],
}

#: The Tianji's own Wuji hand: 5 fingers x 4 joints, each position-actuated by the model's actuators.
WUJI_JOINT_NAMES = [f"finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
#: Contact-capable Wuji links: ``link1`` has no collision geoms, and the fingertip meshes are geoms of ``link4``.
WUJI_PAD_LINK_NAMES = tuple(f"finger{f}_link{k}" for f in range(1, 6) for k in (2, 3, 4))
#: hand -> its module in ``robots.hands`` (its description and sub-controller); ``"wuji"`` is the Tianji's own hand,
#: ``"shadow4f"`` the Shadow hand without its index finger.
HANDS = {
    "wuji": None,
    "sharpa": "sharpa",
    "wuji2": "wuji2",
    "dex3": "dex3",
    "leap": "leap",
    "shadow": "shadow",
    "shadow4f": "shadow",
    "leap_v1": "leap_v1",
    "aero": "aero",
    "umi": "umi",
    "robotiq": "robotiq_2f85",
    "hand": "franka_hand",
}
#: Model variants: Sharpa drawn with its textured high-fidelity meshes (``"hifi"``, the same physics; built locally
#: by ``scripts/build_sharpa_hifi_mjcf.py``), Wuji 2 with closed collision hulls for IPC (``"fold"``).
VARIANTS = {"sharpa": ("hifi",), "wuji2": ("fold",)}


def _model(name: str) -> str:
    return str(get_asset_path("robots", "tianji_marvin_arms", name))


def arm_sub_controller(side: str, target_link: Any = None) -> Dict[str, Any]:
    """The ``side`` arm's ``eef_pose`` sub-controller (IK on ``target_link``)."""
    return {
        "controller_type": "eef_pose",
        "joint_names": list(ARM_JOINT_NAMES[side]),
        "max_joint_pos_vel": MAX_JOINT_POS_VEL,
        "min_joint_pos_delta_per_step": MIN_JOINT_POS_DELTA_PER_STEP,
        "Kp": list(ARM_KP),
        "Kd": list(ARM_KD),
        "target_link": target_link,
    }


def arm_parts() -> Dict[str, RobotPart]:
    """``{"left_arm": base + left arm, "right_arm": the right arm}``, each with its ``eef_pose`` sub-controller (no
    target yet), its home and a ``"wrist"`` frame (``Link7``), the left one also a ``"base"`` frame (the base, which
    the stand is mounted on); the right arm's mount pose is its pose on the base (it stands on its own there, see the
    module docstring)."""
    right_file = _model("tianji_marvin_right_arm.xml")
    mount_pos, mount_quat = mjcf_mount_pose(right_file)
    parts = {}
    for side, file, frames, mount in (
        ("left", _model("tianji_marvin_base_left_arm.xml"),
         {"wrist": PartFrame(WRIST_LINK["left"]), "base": PartFrame("base")}, (None, None)),
        ("right", right_file, {"wrist": PartFrame(WRIST_LINK["right"])}, (mount_pos, mount_quat)),
    ):
        parts[f"{side}_arm"] = RobotPart(
            description_file=file,
            sub_controllers={f"{side}_arm": arm_sub_controller(side)},
            keyframe=RobotKeyframe(joint_position=torch.tensor(ARM_HOME[side]), joint_names=ARM_JOINT_NAMES[side]),
            frames=frames,
            mount_pos=mount[0],
            mount_quat=mount[1],
        )
    return parts


def hand_sub_controller(hand: str) -> Dict[str, Any]:
    """The hand's sub-controller on the Tianji: its ``robots.hands`` description's, with the arm targeting the palm
    frame."""
    if hand == "wuji":
        return {
            "controller_type": "joint_position",
            "joint_names": list(WUJI_JOINT_NAMES),
            "is_grasping_fn": make_is_grasping(WUJI_PAD_LINK_NAMES),
        }
    mod = importlib.import_module(f"unienv_genesis_collection.robots.hands.{HANDS[hand]}")
    cfg = copy.copy(getattr(mod, "GRIPPER_SUB_CONTROLLER", None) or mod.HAND_SUB_CONTROLLER)
    if hand == "shadow4f":
        # Shadow without its index finger: its controller sliced in the original order (the kept joints keep their
        # gains).
        keep = [i for i, j in enumerate(cfg["joint_names"]) if not j.startswith("ff_")]
        for key in ("joint_names", "Kp", "Kd"):
            cfg[key] = [cfg[key][i] for i in keep]
        cfg["is_grasping_fn"] = make_is_grasping(p for p in mod.FINGER_PAD_LINK_NAMES if not p.startswith("ff_"))
    if "eef_tip_offset" in cfg:  # the arm targets the palm frame, which is already the grasp centre
        cfg["eef_tip_offset"] = [0.0, 0.0, 0.0]
    return cfg


def hand_part(hand: str, side: str, variant: Optional[str] = None) -> RobotPart:
    """``hand`` for the ``side`` wrist: ``eef/tianji_<hand>[_<variant>]_<side>.xml``, its sub-controller
    ``"<side>_hand"``, reset to the model's home, frame ``"eef"`` (its palm frame)."""
    if hand not in HANDS:
        raise ValueError(f"unknown hand {hand!r}: one of {tuple(HANDS)}")
    check_side(side)
    if variant is not None and variant not in VARIANTS.get(hand, ()):
        raise ValueError(f"hand {hand!r} has no variant {variant!r} (variants: {VARIANTS.get(hand, ())})")
    return eef_part(
        f"tianji_{hand}{'_' + variant if variant else ''}_{side}",
        {f"{side}_hand": hand_sub_controller(hand)},
        home="model",
        eef_frame=PartFrame("wuji_palm" if hand == "wuji" else "palm"),
    )


def default_sub_controllers(hand: str = "wuji") -> Dict[str, Dict[str, Any]]:
    """The default sub-controllers of :class:`TianjiMarvin` with ``hand``, by name."""
    out = {}
    for side in SIDES:
        palm = "wuji_palm" if hand == "wuji" else "palm"
        out[f"{side}_arm"] = arm_sub_controller(side, PartLink(f"{side}_hand", palm))
        out[f"{side}_hand"] = hand_sub_controller(hand)
    return out


def stand_part() -> RobotPart:
    """The stand under the Tianji's base (``tianji_marvin_stand/tianji_stand.xml``): one jointless body in the base
    frame, to mount on the left arm part's ``"base"`` frame. Its collision shapes are boxes and convex hulls; no
    controllers, no keyframe."""
    path = get_asset_path("robots", "tianji_marvin_stand") / "tianji_stand.xml"  # the folder: meshes and textures
    mount_pos, mount_quat = mjcf_mount_pose(path)
    return RobotPart(description_file=str(path), sub_controllers={}, mount_pos=mount_pos, mount_quat=mount_quat)


class TianjiMarvin(RobotAssemblyNode):
    """The Tianji Marvin dual-arm robot with a hand on each wrist (see the module docstring).

    Parts (and entities): ``"left_arm"`` (the base and the left arm; entity ``name``), ``"left_hand"``,
    ``"right_arm"``, ``"right_hand"`` (entities ``f"{name}_{part}"``), and with ``stand=True`` ``"stand"``.

    Args:
        world: GenesisWorld instance
        hand: one of :data:`HANDS` (default: the Tianji's own Wuji hand)
        name: The robot's name
        pos, quat: Base pose
        left, right: Hand parts replacing ``hand`` on that wrist (e.g. ``hand_part("sharpa", "left", "hifi")``)
        variant: A model variant of ``hand`` (:data:`VARIANTS`)
        stand: Put the stand under the base (:func:`stand_part`; off by default): it collides with the arms, the hands
            and the scene. The floor is 0.870 m below the base.
        sub_controllers: ``{name: config}`` overriding default sub-controllers (``"left_arm"``, ``"right_arm"``,
            ``"left_hand"``, ``"right_hand"``) by name; each drives the part of the same name, and an arm's
            ``target_link`` defaults to its hand's palm frame (``target_link=None``: none).
        **shared_controller_kwargs: Options given to every sub-controller (e.g. ``gravity_compensation=True``).
    """

    def __init__(
        self,
        world: GenesisWorld,
        hand: str = "wuji",
        name: str = "tianji",
        pos: Optional[tuple] = None,
        quat: Optional[tuple] = None,
        *,
        left: Optional[RobotPart] = None,
        right: Optional[RobotPart] = None,
        variant: Optional[str] = None,
        stand: bool = False,
        sub_controllers: Optional[Dict[str, Dict[str, Any]]] = None,
        control_timestep: Optional[float] = None,
        update_timestep: Optional[float] = None,
        **shared_controller_kwargs,
    ):
        self.hand = hand
        arms = arm_parts()
        hands = {}
        for side, given in (("left", left), ("right", right)):
            if given is None:
                given = hand_part(hand, side, variant)
            elif list(given.sub_controllers) != [f"{side}_hand"]:
                # A hand part from elsewhere (e.g. ``robots.hands``): its one sub-controller becomes "<side>_hand".
                if len(given.sub_controllers) != 1:
                    raise ValueError(
                        f"the {side} hand part must have one sub-controller, not {list(given.sub_controllers)}"
                    )
                (cfg,) = given.sub_controllers.values()
                given = dataclasses.replace(given, sub_controllers={f"{side}_hand": cfg})
            hands[f"{side}_hand"] = given
        for side in SIDES:  # each arm targets its hand's palm frame
            eef = hands[f"{side}_hand"].frames.get("eef")
            if eef is not None:
                arm = arms[f"{side}_arm"]
                cfg = {**arm.sub_controllers[f"{side}_arm"], "target_link": PartLink.of_frame(f"{side}_hand", eef)}
                arms[f"{side}_arm"] = dataclasses.replace(arm, sub_controllers={f"{side}_arm": cfg})
        parts = {"left_arm": arms["left_arm"], "left_hand": hands["left_hand"]}
        mounts = [PartMount(child="left_hand", parent="left_arm", parent_frame="wrist"),
                  PartMount(child="right_hand", parent="right_arm", parent_frame="wrist")]
        if stand:
            # In the base's tree, before the right arm: Genesis attaches a part only where no other tree with DOFs
            # comes between the parent's root and it.
            parts["stand"] = stand_part()
            mounts.append(PartMount(child="stand", parent="left_arm", parent_frame="base"))
        parts.update(right_arm=arms["right_arm"], right_hand=hands["right_hand"])
        super().__init__(
            world,
            parts=parts,
            mounts=mounts,
            name=name,
            pos=pos,
            quat=quat,
            sub_controllers=sub_controllers,
            control_timestep=control_timestep,
            update_timestep=update_timestep,
            **shared_controller_kwargs,
        )
