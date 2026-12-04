"""Build left and right FR3 + bare Wuji Hand 2.2 models for the Tianji mount builder.

Wuji 2's source extends along -z; positive flexion curls toward +y on the
right, -y on the left. Use the Wuji v1 convention in the generated palm frame
(+x curl, +z forward, thumb on +y right / -y left). Keep the frame at the
wrist, not the knuckles, so Tianji policies can use wrist-relative targets.

Run from the repository root: python scripts/build_fr3_wuji2_mjcf.py
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import numpy as np

from _fr3_eef_mjcf import NAMED, ROBOTS, hand_assets, mount_transform, palm_frame, set_pose, write_model

SOURCE = "wuji2_hand"


def build(side: str) -> pathlib.Path:
    hand = ET.parse(ROBOTS / SOURCE / "mjcf" / f"{side}.xml").getroot()
    side_prefix = f"{side[0]}_"
    for elem in hand.iter():
        for attr in NAMED:
            value = elem.get(attr, "")
            if value.startswith(side_prefix):
                elem.set(attr, value.removeprefix(side_prefix).replace("_finger_", "_"))
        # Use the project's visual/collision groups; both use the original meshes.
        if elem.tag == "geom":
            visual = elem.get("contype") == "0"
            elem.set("group", "2" if visual else "3")
            if not visual:
                elem.set("density", "0")  # all source bodies have explicit inertias

    root = hand.find("worldbody").find("body")
    sign = 1 if side == "right" else -1
    x, y, z = np.array([[0., sign, 0.], [sign, 0., 0.], [0., 0., -1.]])
    root.append(palm_frame(np.zeros(3), x, y, z))
    set_pose(root, mount_transform(x, y, z, np.array([0., -0.018 * sign, -0.05])))

    defaults = ET.Element("default", {"class": "wuji2"})
    defaults.extend(hand.find("default"))
    return write_model(
        f"wuji2_{side}", root, [defaults], hand_assets(hand, SOURCE, f"meshes/{side}"),
        list(hand.find("actuator")),
        extra_excludes=(("fr3_link7", "mount"), ("fr3_link6", "mount")),
        contacts=[(e.attrib["body1"], e.attrib["body2"]) for e in hand.find("contact")],
        n_hand_joints=20,
        hand_childclass="wuji2",
        directory="franka_fr3_wuji2",
        comment="Bare Wuji Hand 2.2 (see assets/robots/wuji2_hand/SOURCE.txt).",
    )


if __name__ == "__main__":
    for side in ("left", "right"):
        print(build(side))
