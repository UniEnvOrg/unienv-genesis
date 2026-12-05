"""Tianji Marvin dual-arm robot with another end effector on each arm in place of its Wuji hands.

The robot is :class:`~unienv_genesis_collection.robots.arms.tianji_marvin.TianjiMarvin` with ``hand``: each hand is
mounted inline on ``Link7`` as the Tianji carries its Wuji (``eef/tianji_<hand>_<side>.xml``), with a ``palm`` frame
(dexterous hands: +x out of the palm, +z along the fingers; grippers: +z the approach, +y the closing direction) that
the arm controllers target, and its own controller from its FR3 description.

Hands: :data:`HANDS`; variants: :data:`VARIANTS` (``"hifi"``: Sharpa's high-fidelity visuals, ``"fold"``: Wuji 2 with
closed IPC collision hulls).
"""

from typing import Optional

from unienv_genesis import GenesisWorld
from unienv_genesis_collection.robots.arms.tianji_marvin import (
    HANDS as _ALL_HANDS,
    SIDES,
    VARIANTS,
    TianjiMarvin,
    default_sub_controllers,
    hand_sub_controller,
)

__all__ = ["HANDS", "SIDES", "VARIANTS", "TianjiMarvinWithHand", "default_sub_controllers", "hand_sub_controller"]

#: The hands other than the Tianji's own Wuji (``TianjiMarvinWuji``).
HANDS = {h: v for h, v in _ALL_HANDS.items() if h != "wuji"}


class TianjiMarvinWithHand(TianjiMarvin):
    """Tianji Marvin 14-DOF dual-arm robot with ``hand`` on each arm (see the module docstring).

    Args:
        world: GenesisWorld instance
        hand: one of :data:`HANDS`
        name: The robot's name
        pos, quat: Base pose
        variant: a model variant of ``hand`` (:data:`VARIANTS`)
        visual_fidelity: ``"high"`` for the Sharpa hand: the ``"hifi"`` variant (the same physics).
        **kwargs: Forwarded to :class:`TianjiMarvin` (``sub_controllers=...``, shared controller options).
    """

    def __init__(
        self,
        world: GenesisWorld,
        hand: str,
        name: str = "tianji",
        pos: tuple = None,
        quat: tuple = None,
        *,
        variant: Optional[str] = None,
        visual_fidelity: str = "low",
        **kwargs,
    ):
        if hand not in HANDS:
            raise ValueError(f"unknown hand {hand!r}: one of {tuple(HANDS)}")
        if visual_fidelity != "low":
            if hand != "sharpa" or visual_fidelity != "high":
                raise ValueError(f"only the Sharpa hand has high-fidelity visuals, not {hand!r} / {visual_fidelity!r}")
            variant = "hifi"
        super().__init__(world, hand, name=name, pos=pos, quat=quat, variant=variant, **kwargs)
