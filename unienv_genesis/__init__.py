"""UniEnv Genesis Adaptor - GPU-accelerated physics simulation using Genesis."""

import os as _os

from unienv_genesis.world import *
from unienv_genesis.nodes.entities import *
from unienv_genesis.nodes.sensors import (
    SensorNode,
    CameraSensorNode,
    CameraSensorNodeOptions,
    FocusedSegmentationPointProposer,
    PointProposer,
    UniformSegmentationPointProposer,
    KeypointTrackerNode,
    JointStateSensorNode,
    JointStateSensorNodeOptions,
    EndEffectorStateSensorNode,
    EndEffectorStateSensorNodeOptions,
    IMUSensorNode,
    IMUSensorNodeOptions,
    ContactForceSensorNode,
    ContactForceSensorNodeOptions,
    ContactSensorNode,
    ContactSensorNodeOptions,
)

from unienv_genesis.utils.kernel_cache import remove_stale_kernel_cache_locks

# A lock left on the kernel cache by a killed process disables the cache for every later run
# (see unienv_genesis.utils.kernel_cache).
if not _os.environ.get("UNIENV_GENESIS_KEEP_KERNEL_CACHE_LOCKS"):
    remove_stale_kernel_cache_locks()

__version__ = "0.0.3a2"

__all__ = [
    "GenesisWorld",
    # Entity nodes
    "EntityNode",
    "RobotDescriptionNode",
    "RobotKeyframe",
    # Controllers
    "EntityController",
    "DiscreteEntityController",
    "JointPositionAndVelocityController",
    "JointPositionController",
    "JointVelocityController",
    "EndEffectorPoseController",
    "CombinedController",
    "MimicJointPositionAndVelocityController",
    "MimicJointPositionController",
    "MimicJointVelocityController",
    # Sensors
    "SensorNode",
    "CameraSensorNode",
    "CameraSensorNodeOptions",
    "FocusedSegmentationPointProposer",
    "PointProposer",
    "UniformSegmentationPointProposer",
    "KeypointTrackerNode",
    "JointStateSensorNode",
    "JointStateSensorNodeOptions",
    "EndEffectorStateSensorNode",
    "EndEffectorStateSensorNodeOptions",
    "IMUSensorNode",
    "IMUSensorNodeOptions",
    "ContactForceSensorNode",
    "ContactForceSensorNodeOptions",
    "ContactSensorNode",
    "ContactSensorNodeOptions",
]
