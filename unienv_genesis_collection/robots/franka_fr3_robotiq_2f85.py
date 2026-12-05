"""Franka Research FR3 robot descriptor with Robotiq 2F-85 gripper.

MJCF sources (Apache 2.0):
  Arm:     https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3
  Gripper: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85_v4
"""

from unienv_genesis import GenesisWorld
from unienv_genesis.nodes.sensors.camera_node import CameraSensorNodeOptions
from unienv_genesis.options.attach_option import AttachFromName
from unienv_genesis_collection.robots.arms.franka_fr3 import FrankaFR3Assembly
from unienv_genesis_collection.sensors.cameras.zed import get_zed_mini_camera_options, ZedSupportedResolution


class FrankaFR3WithRobotiq2F85(FrankaFR3Assembly):
    """Franka Research FR3 7-DOF arm with Robotiq 2F-85 gripper.

    Assembled at run time: the FR3 arm (``robots.arms.franka_fr3``) with ``robots.hands.robotiq_2f85.part()`` on its
    flange. Sub-controllers ``"arm"`` (``eef_pose`` on the gripper's ``"eef"`` frame) and ``"gripper"``; entities
    ``name`` (the arm) and ``f"{name}_gripper"``.

    Args:
        world: GenesisWorld instance
        name: The robot's name
        pos, quat: Base pose
        **kwargs: Forwarded to :class:`FrankaFR3Assembly` (``arm=``, ``sub_controllers=``, shared controller
            options such as ``gravity_compensation=True``).
    """

    def __init__(
        self,
        world: GenesisWorld,
        name: str = "franka",
        pos: tuple = None,
        quat: tuple = None,
        **kwargs,
    ):
        from unienv_genesis_collection.robots.hands import robotiq_2f85 as _hand

        super().__init__(world, _hand.part(), name=name, pos=pos, quat=quat, eef_name="gripper", **kwargs)

    def get_droid_gripper_cam_options(
        self,
        resolution : ZedSupportedResolution,
        **kwargs
    ) -> CameraSensorNodeOptions:
        # https://github.com/arhanjain/sim-evals/blob/main/src/sim_evals/environments/droid_environment.py
        orig_pos = (0.011, -0.031, -0.074)
        orig_quat = (-0.420, 0.570, 0.576, -0.409)
        """
        We apply
        R_usd_to_mjcf:
        [[0 -1 0]
        [0 0 -1]
        [1 0 0]]
        """
        
        pos  = (0.031, 0.074, -0.011)
        quat = (0.0025, 0.0085, 0.9873, 0.1585)  # (w, x, y, z)
        return get_zed_mini_camera_options(
            resolution,
            pos=pos,
            quat=quat,
            attach=AttachFromName(self.entity_name("gripper"), "g_base"),
            near=kwargs.pop("near", 0.01),
            **kwargs
        )
