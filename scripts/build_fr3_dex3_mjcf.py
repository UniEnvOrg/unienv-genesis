"""Convert Unitree's left and right Dex3-1 URDFs for the Tianji mount builder.

Run from the repository root: python scripts/build_fr3_dex3_mjcf.py
The intermediate FR3 models preserve the vendor geometry, inertias, joint axes,
ranges and effort limits. They also supply a common palm frame at the wrist.
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from _fr3_eef_mjcf import ROBOTS, fmt, mount_transform, palm_frame, set_pose, write_model

SOURCE = "dex3_1"
SEGMENTS = {"thumb": ("base", "middle", "distal"), "index": ("proximal", "distal"),
            "middle": ("proximal", "distal")}


def _pose(origin: ET.Element) -> dict[str, str]:
    xyzw = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_quat()
    return {"pos": origin.get("xyz"), "quat": fmt(xyzw[[3, 0, 1, 2]])}


def build(side: str) -> pathlib.Path:
    src = ET.parse(ROBOTS / SOURCE / f"dex3_1_{side[0]}.urdf").getroot()
    prefix = f"{side}_hand_"
    links = {e.get("name"): e for e in src.findall("link")}
    joints = {e.get("name"): e for e in src.findall("joint")}
    root = ET.Element("body", name="housing")
    assets: dict[str, ET.Element] = {}
    actuators, excludes = [], []

    def add_link(body: ET.Element, src_link: ET.Element) -> None:
        inertial = src_link.find("inertial")
        p = _pose(inertial.find("origin"))
        if p["quat"] != "1 0 0 0":
            raise ValueError("Dex3 full inertia must be in the body frame")
        I = inertial.find("inertia")
        ET.SubElement(body, "inertial", pos=p["pos"], mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(I.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for kind in ("visual", "collision"):
            for j, elem in enumerate(src_link.findall(kind)):
                geom = ET.SubElement(body, "geom", name=f"{body.get('name')}_{kind}{j}",
                                     **_pose(elem.find("origin")))
                shape = elem.find("geometry")[0]
                geom.set("type", shape.tag)
                if shape.tag == "mesh":
                    name = f"dex3_{body.get('name')}"
                    assets.setdefault(name, ET.Element("mesh", name=name, file=f"../{SOURCE}/{shape.get('filename')}"))
                    geom.set("mesh", name)
                elif shape.tag == "box":
                    geom.set("size", fmt(0.5 * np.fromstring(shape.get("size"), sep=" ")))
                else:
                    raise ValueError(f"Unexpected Dex3 URDF shape {shape.tag}")
                if kind == "visual":
                    geom.attrib.update(group="2", contype="0", conaffinity="0", rgba="0.2 0.2 0.2 1")
                else:
                    geom.attrib.update(group="3", contype="1", conaffinity="1", friction="1.3 0.01 0.001",
                                       rgba="0 0 0 0", density="0")

    add_link(root, links[prefix + "palm_link"])
    for finger, segments in SEGMENTS.items():
        parent = root
        for i, segment in enumerate(segments):
            name = f"{finger}_{i}"
            j = joints[f"{prefix}{name}_joint"]
            body = ET.SubElement(parent, "body", name=f"{finger}_{segment}", **_pose(j.find("origin")))
            lim = j.find("limit")
            effort = lim.get("effort")
            max_force = f"-{effort} {effort}"
            ET.SubElement(body, "joint", name=name, type="hinge", axis=j.find("axis").get("xyz"), limited="true",
                          range=f"{lim.get('lower')} {lim.get('upper')}", actuatorfrclimited="true",
                          actuatorfrcrange=max_force)
            add_link(body, links[j.find("child").get("link")])
            actuators.append(ET.Element("motor", name=f"dex3_{name}", joint=name,
                                        forcelimited="true", forcerange=max_force))
            # The mating hinge parts touch in the official meshes. Keep contacts between
            # separate fingers, and between the palm and the distal pads, enabled.
            excludes.append((parent.get("name"), body.get("name")))
            parent = body

    sign = 1 if side == "right" else -1
    # Unitree's fingers extend along +X, curling toward +Y (right) / -Y (left).
    x, y, z = np.array([[0., sign, 0.], [0., 0., sign], [1., 0., 0.]])
    root.append(palm_frame(np.zeros(3), x, y, z))
    set_pose(root, mount_transform(x, y, z, [0.04, -0.02 * sign, 0.]))
    defaults = ET.Element("default", {"class": "dex3"})
    ET.SubElement(defaults, "joint", damping="0.04", armature="0.001", frictionloss="0.015")
    return write_model(
        f"dex3_{side}", root, [defaults], list(assets.values()), actuators, contacts=excludes,
        extra_excludes=(("fr3_link7", "housing"), ("fr3_link6", "housing")), n_hand_joints=7,
        hand_childclass="dex3", directory="franka_fr3_dex3",
        comment="Unitree Dex3-1, from scripts/build_fr3_dex3_mjcf.py (assets/robots/dex3_1/SOURCE.txt).",
    )


if __name__ == "__main__":
    for side in ("left", "right"):
        print(build(side))
