"""Tests for the three Franka robot definition files (Phase 2 runtime lane).

Covers, for ``franka_emika_panda``, ``franka_fr3_hand`` and
``franka_fr3_robotiq_2f85``:

  - The active arm ``max_joint_pos_vel`` is the simulation IK velocity limit
    of 0.4 rad/s (a scalar), with the Franka hardware per-joint limits retained
    only as reference constants (including the legacy
    ``DROID_FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS`` alias).
  - Grasp detection resolves every configured pad link, raises a clear error
    when a configured pad link name does not exist on the robot (instead of
    silently reporting "not grasping"), and performs the pad comparison on
    the contact tensor's device (CPU, and CUDA where available), honouring
    the batched ``valid_mask``.
  - Integration: the default combined controller of ``FrankaEmikaPanda``
    wires the 0.4 rad/s limit into the arm sub-controller.
  - ``FrankaFR3WithRobotiq2F85``: the arm EEF is the flange (``g_base``, no
    offset) and the gripper tip, 0.159 m along the approach axis, is the
    gripper sub-controller's ``eef_tip_offset``.
"""

from __future__ import annotations

import pytest
import torch
import genesis as gs
from genesis.constants import backend as gs_backend

if not gs._initialized:
    gs.init(backend=gs_backend.cpu)

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots import franka_emika_panda
from unienv_genesis_collection.robots.arms import franka_fr3
from unienv_genesis_collection.robots.hands import franka_hand, robotiq_2f85
from unienv_genesis_collection.robots.franka_emika_panda import FrankaEmikaPanda
from unienv_genesis_collection.robots.franka_fr3_robotiq_2f85 import FrankaFR3WithRobotiq2F85
from unienv_genesis_refpolicy.base.tip_frame import TipFrameEEFController, tip_frame_controller
from unienv_interface.world import WorldEnv

class _Variant:
    """A Franka robot's arm constants module and its default arm / gripper sub-controller configs."""

    def __init__(self, name, constants, arm, gripper, pads):
        self.__name__, self.constants, self.arm, self.gripper, self.pads = name, constants, arm, gripper, pads


_FR3_ARM = franka_fr3.fr3_arm_part().sub_controllers["arm"]
_VARIANT_MODULES = [
    _Variant("franka_emika_panda", franka_emika_panda, franka_emika_panda._DEFAULT_SUB_CONTROLLERS["arm"],
             franka_emika_panda._DEFAULT_SUB_CONTROLLERS["gripper"], ["left_finger", "right_finger"]),
    _Variant("franka_fr3_hand", franka_fr3, _FR3_ARM, franka_hand.GRIPPER_SUB_CONTROLLER,
             ["left_finger", "right_finger"]),
    _Variant("franka_fr3_robotiq_2f85", franka_fr3, {**_FR3_ARM, **robotiq_2f85.ARM_OVERRIDES},
             robotiq_2f85.GRIPPER_SUB_CONTROLLER, ["g_left_pad", "g_right_pad"]),
]
_HARDWARE_LIMITS = [2.075, 2.075, 2.075, 2.075, 2.51, 2.51, 2.51]


# ---------------------------------------------------------------------------
# Velocity-limit configuration
# ---------------------------------------------------------------------------

# Raised from the 0.2 rad/s DROID teleop limit, which was too slow in simulation
# to track transport waypoints.
ARM_IK_VEL_LIMIT = 0.4


@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_arm_max_joint_pos_vel_is_droid_limit(mod):
    """Active arm rate limit is the scalar 0.4 rad/s IK velocity limit."""
    assert mod.constants.DROID_FRANKA_ARM_IK_VEL_LIMIT == ARM_IK_VEL_LIMIT
    limit = mod.arm["max_joint_pos_vel"]
    assert isinstance(limit, float) and limit == ARM_IK_VEL_LIMIT, (
        f"{mod.__name__}: arm max_joint_pos_vel should be the scalar "
        f"{ARM_IK_VEL_LIMIT} rad/s, got {limit!r}"
    )


@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_hardware_limits_kept_as_reference_only(mod):
    """Hardware per-joint limits remain available as reference constants."""
    ref = mod.constants.FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS
    assert torch.allclose(ref, torch.tensor(_HARDWARE_LIMITS))
    # The legacy DROID_-prefixed name remains as a backward-compatible
    # alias bound to the very same reference tensor.
    assert hasattr(mod.constants, "DROID_FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS")
    alias = mod.constants.DROID_FRANKA_HARDWARE_ARM_JOINT_VEL_LIMITS
    assert alias is ref
    assert torch.allclose(alias, torch.tensor(_HARDWARE_LIMITS))
    # The reference constant must not leak into the active controller config.
    assert mod.arm["max_joint_pos_vel"] is not ref


# ---------------------------------------------------------------------------
# Grasp-detection helpers
# ---------------------------------------------------------------------------

class _FakeLink:
    def __init__(self, name, idx):
        self.name = name
        self.idx = idx


class _FakeRobotEntity:
    """Minimal stand-in for a RigidEntity for grasp-detection tests."""

    def __init__(self, links, contacts):
        self.name = "fake_franka"
        self.links = links
        self._contacts = contacts

    def get_contacts(self, with_entity=None):
        return self._contacts


def _variant_pads(mod):
    return mod.gripper["is_grasping_fn"], mod.pads


def _make_entity(mod, device, batched):
    fn, names = _variant_pads(mod)
    links = [_FakeLink("base", 0), _FakeLink("wrist", 4)]
    links += [_FakeLink(n, 5 + i) for i, n in enumerate(names)]
    if batched:
        # (B=2, n_contacts=2): env 0 touches pad link 5 (valid);
        # env 1 touches pad link 5 too, but the contact is invalid.
        contacts = {
            "link_a": torch.tensor([[5, 4], [5, 4]], device=device),
            "link_b": torch.tensor([[4, 4], [4, 4]], device=device),
            "force_a": torch.zeros(2, 2, 3, device=device),
            "valid_mask": torch.tensor(
                [[True, True], [False, True]], device=device,
            ),
        }
    else:
        # One contact on pad link 6, one on a non-pad link.
        contacts = {
            "link_a": torch.tensor([6, 4], device=device),
            "link_b": torch.tensor([4, 4], device=device),
            "force_a": torch.zeros(2, 3, device=device),
        }
    return fn, _FakeRobotEntity(links, contacts), links


@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_is_grasping_unbatched(mod):
    fn, robot, _ = _make_entity(mod, torch.device("cpu"), batched=False)
    assert bool(fn(robot, target_entity=None)) is True

    # No pad contact -> False.
    robot._contacts["link_a"] = torch.tensor([4, 4])
    assert bool(fn(robot, target_entity=None)) is False


@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_is_grasping_batched_valid_mask(mod):
    fn, robot, _ = _make_entity(mod, torch.device("cpu"), batched=True)
    result = fn(robot, target_entity=None)
    assert result.shape == (2,)
    assert result.dtype == torch.bool
    # env 0 has a valid pad contact; env 1's pad contact is masked out.
    assert result.tolist() == [True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_is_grasping_cuda_contacts(mod):
    """Pad-index comparison must run on the contact tensor's device."""
    device = torch.device("cuda")
    fn, robot, _ = _make_entity(mod, device, batched=False)
    assert bool(fn(robot, target_entity=None)) is True

    fn, robot, _ = _make_entity(mod, device, batched=True)
    result = fn(robot, target_entity=None)
    assert result.device.type == "cuda"
    assert result.tolist() == [True, False]


@pytest.mark.parametrize("mod", _VARIANT_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_is_grasping_missing_pad_link_fails_loudly(mod):
    """Unresolvable configured pad links must raise, not silently report False."""
    fn, names = _variant_pads(mod)
    # Entity whose links lack the second pad link name.
    links = [_FakeLink("base", 0), _FakeLink(names[0], 5)]
    contacts = {
        "link_a": torch.tensor([5]),
        "link_b": torch.tensor([0]),
        "force_a": torch.zeros(1, 3),
    }
    robot = _FakeRobotEntity(links, contacts)
    with pytest.raises(ValueError, match=names[1]):
        fn(robot, target_entity=None)


# ---------------------------------------------------------------------------
# Integration: default combined controller wiring (Panda)
# ---------------------------------------------------------------------------

def test_panda_combined_controller_uses_droid_limit():
    world = GenesisWorld()
    robot = FrankaEmikaPanda(world, name="franka")  # default: combined controller
    env = WorldEnv(world, [robot], render_mode=None)
    env.reset(seed=0, reload=True)

    arm_limit = robot.controller["arm"].max_joint_pos_vel
    assert arm_limit is not None
    flat = arm_limit[0] if arm_limit.dim() == 2 else arm_limit
    assert flat.numel() == 7
    assert torch.allclose(flat, torch.full_like(flat, ARM_IK_VEL_LIMIT)), (
        f"Arm sub-controller limit should be {ARM_IK_VEL_LIMIT} rad/s on all 7 joints, got {flat}"
    )

    env.close()


# ---------------------------------------------------------------------------
# FR3 + Robotiq: flange EEF, gripper tip offset
# ---------------------------------------------------------------------------

def test_fr3_robotiq_arm_eef_is_flange_and_gripper_has_tip_offset():
    eef = robotiq_2f85.part().frames["eef"]
    gripper = robotiq_2f85.GRIPPER_SUB_CONTROLLER
    assert eef.link_name == "g_base"
    assert tuple(eef.pos) == (0.0, 0.0, 0.0) and tuple(eef.quat) == (1.0, 0.0, 0.0, 0.0)
    assert gripper["eef_tip_offset"] == [0.0, 0.0, 0.159]
    # The tip lies along the approach axis the grasp policies align.
    assert gripper["approach_direction"] == [0.0, 0.0, 1.0]


def test_fr3_robotiq_tip_frame_is_flange_plus_offset():
    world = GenesisWorld()
    robot = FrankaFR3WithRobotiq2F85(world, name="franka")
    env = WorldEnv(world, [robot], render_mode=None)
    env.reset(seed=0, reload=True)

    arm, gripper = robot.controller["arm"], robot.controller["gripper"]
    tip = tip_frame_controller(arm, gripper)
    assert isinstance(tip, TipFrameEEFController)

    # The gripper is an entity of its own; the arm's EEF is g_base (fr3_link7 plus g_base's fixed offset).
    link = robot.part_entities["gripper"].get_link("g_base")
    link_pos, link_quat = link.get_pos(), link.get_quat()
    flange_pos, flange_quat = arm.get_eef_pose_absolute()
    assert torch.allclose(flange_pos, link_pos, atol=1e-5)
    assert torch.allclose(flange_quat, link_quat, atol=1e-5)

    tip_pos, tip_quat = tip.get_eef_pose_absolute()
    rotation = gs.utils.geom.quat_to_R(link_quat.cpu().numpy())
    expected = link_pos.cpu() + torch.as_tensor(rotation[:, 2] * 0.159, dtype=torch.float32)
    assert torch.allclose(tip_pos.cpu(), expected, atol=1e-5)
    assert torch.allclose(tip_quat, flange_quat, atol=1e-6)

    # IK for the current tip pose holds the arm: the error is ~0.
    _, error = tip.solve_ik_absolute(tip_pos, tip_quat)
    assert float(error.abs().max()) < 1e-3

    env.close()


# ---------------------------------------------------------------------------
# Space metadata of every collection robot (default combined controllers)
# ---------------------------------------------------------------------------

_COLLECTION_ROBOTS = [
    ("franka_emika_panda", "FrankaEmikaPanda"),
    ("franka_fr3_hand", "FrankaFR3WithHand"),
    ("franka_fr3_robotiq_2f85", "FrankaFR3WithRobotiq2F85"),
    ("franka_fr3_sharpa", "FrankaFR3WithSharpa"),
    ("franka_fr3_allegro", "FrankaFR3WithAllegro"),
    ("franka_fr3_leap", "FrankaFR3WithLeap"),
    ("franka_fr3_wuji", "FrankaFR3WithWuji"),
    ("franka_fr3_shadow", "FrankaFR3WithShadow"),
    ("franka_fr3_dexee", "FrankaFR3WithDexee"),
    ("franka_fr3_aero", "FrankaFR3WithAero"),
    ("franka_fr3_leap_v1", "FrankaFR3WithLeapV1"),
    ("franka_fr3_umi", "FrankaFR3WithUmi"),
    ("franka_fr3_aloha", "FrankaFR3WithAloha"),
    ("tianji_marvin_wuji", "TianjiMarvinWuji"),
]


@pytest.mark.parametrize("module_name, class_name", _COLLECTION_ROBOTS, ids=[m for m, _ in _COLLECTION_ROBOTS])
def test_collection_robot_spaces_are_described(module_name, class_name):
    """Every space of the robot validates; EEF poses name their link and virtual EEF offset."""
    import importlib

    from unienv_interface.space.space_utils.metadata_utils import validate_metadata

    module = importlib.import_module(f"unienv_genesis_collection.robots.{module_name}")
    robot = getattr(module, class_name)(GenesisWorld(), name="robot")
    validate_metadata(robot.observation_space)
    validate_metadata(robot.action_space)

    n_eef = 0
    configs = getattr(robot, "sub_controller_configs", None) or module._DEFAULT_SUB_CONTROLLERS
    for sub_name, config in configs.items():
        controller = robot.controller[sub_name]
        validate_metadata(controller.get_action_dict_space())
        if config.get("target_link") is None:
            continue
        # As the built controller resolved it (an assembly resolves a link of another part to its own link + offset).
        attachment = controller.target_link_attachment
        n_eef += 1
        expected = {"link": attachment.link_name}
        offset_pos = attachment.offset_pos
        if offset_pos is not None and any(float(v) != 0.0 for v in offset_pos):
            quat = attachment.offset_quat if attachment.offset_quat is not None else (1.0, 0.0, 0.0, 0.0)
            expected["eef_offset_pos"] = [float(v) for v in offset_pos]
            expected["eef_offset_quat"] = [float(v) for v in quat]
        obs = robot.observation_space[sub_name]
        action_dict = controller.get_action_dict_space()
        for md in (
            obs["eef_position"].metadata.to_dict(),
            obs["eef_quaternion"].metadata.to_dict(),
            robot.action_space[sub_name].metadata.to_dict(),
            action_dict["target_eef_position"].metadata.to_dict(),
            action_dict["target_eef_quaternion"].metadata.to_dict(),
        ):
            assert md["frame"] == "world", sub_name
            assert {k: v for k, v in md.items() if k == "link" or k.startswith("eef_offset_")} == expected, sub_name
    assert n_eef >= 1


def test_panda_records_the_fingertip_offset():
    """The Panda's arm EEF is the fingertip, 0.1114 m beyond the hand link."""
    robot = FrankaEmikaPanda(GenesisWorld(), name="franka")
    md = robot.observation_space["arm"]["eef_position"].metadata.to_dict()
    assert md["link"] == franka_emika_panda.EE_LINK_NAME
    assert md["eef_offset_pos"] == [0.0, 0.0, 0.1114]
    assert md["eef_offset_quat"] == [1.0, 0.0, 0.0, 0.0]
    assert not any(k.startswith("base_") for k in md)


if __name__ == "__main__":
    for mod in _VARIANT_MODULES:
        test_arm_max_joint_pos_vel_is_droid_limit(mod)
        test_hardware_limits_kept_as_reference_only(mod)
        test_is_grasping_unbatched(mod)
        test_is_grasping_batched_valid_mask(mod)
        test_is_grasping_missing_pad_link_fails_loudly(mod)
    test_panda_combined_controller_uses_droid_limit()
    test_fr3_robotiq_arm_eef_is_flange_and_gripper_has_tip_offset()
    test_fr3_robotiq_tip_frame_is_flange_plus_offset()
    print("All tests passed!")
