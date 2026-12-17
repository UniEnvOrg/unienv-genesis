"""Prepare the measured Tianji head camera bracket with Blender (bpy 5.3).

    python scripts/blender/make_tianji_head_mount.py --mesh head_mount.obj --out bracket

Only the pinned lab mesh is required. All collision primitives are authored here.
"""

import argparse
from hashlib import sha256
from math import cos, radians, sin
from pathlib import Path
import sys

import bpy
import numpy as np

MESH_SHA256 = "afc6979da99e91b28de7437ffb4e1ce1e35f120d24f415da4ed63481d6b2b39a"
PITCH = radians(40)  # measured angle of the back plate normal below forward
ROT = np.array([[cos(PITCH), 0, sin(PITCH)], [0, 1, 0], [-sin(PITCH), 0, cos(PITCH)]])


def visual(data, out):
    # Read positions and triangles only; no material or file references.
    lines = data.decode("ascii").splitlines()
    points = [tuple(map(float, line.split()[1:])) for line in lines if line.startswith("v ")]
    faces = [tuple(int(i) - 1 for i in line.split()[1:]) for line in lines if line.startswith("f ")]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("bracket")
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("bracket", mesh)
    bpy.context.collection.objects.link(obj)
    result = bpy.ops.wm.obj_export(filepath=str(out / "bracket.obj"), forward_axis="Y", up_axis="Z",
                                   export_materials=False, export_uv=False, export_triangulated_mesh=True)
    if "FINISHED" not in result:
        raise RuntimeError("Bracket mesh export failed")
    return np.asarray(points)


def rear_seat(points):
    """Midpoint of the four clearance circles on the inner (camera-facing) plane, mm."""
    local = points * 1000 @ ROT
    x, y, z = local.T
    holes = []
    for cy in (-76.7, 76.7):
        for cz in (295.8, 309.8):
            ring = local[(abs(x + 194.57) < 0.01) & (abs(y - cy) < 2) & (abs(z - cz) < 2)]
            if not np.allclose(np.ptp(ring, axis=0), (0, 3.3, 3.3), atol=0.001):
                raise ValueError("Expected 3.3 mm clearance on the rear mounting plane")
            holes.append((ring.min(axis=0) + ring.max(axis=0)) / 2)
    if not np.allclose(np.ptp(holes, axis=0), (0, 153.4, 14), atol=0.001):
        raise ValueError("Unexpected screw pattern")
    return ROT @ np.mean(holes, axis=0)


def vector(mm):
    return " ".join(f"{v / 1000:.9f}" for v in mm)


def collisions(seat):
    """Box centres and full dimensions in millimetres, in base or seat axes."""
    geoms = []

    def box(name, center, size, *, cradle=False, angle=0):
        if cradle:
            center, angle = seat + ROT @ center, PITCH
        geoms.append(f'      <geom name="{name}" class="bracket_collision" pos="{vector(center)}" '
                     f'size="{vector(np.asarray(size) / 2)}" euler="0 {angle:.12g} 0"/>')

    box("top_plate", (0, 0, 202.5), (134.2, 70, 5))
    for side, sign in (("front", 1), ("back", -1)):
        x = sign * 63.6
        box(side, (x, 0, 176.25), (7, 70, 47.5))
        box(side + "_left", (x, 21.25, 127.5), (7, 27.5, 50))
        box(side + "_right", (x, -21.25, 127.5), (7, 27.5, 50))
    box("stem_pad", (42.1, 0, 207), (38, 56, 4))
    box("stem", (43.1, 0, 269), (20, 36, 120))
    box("brace_pad", (-31.55, 0, 207), (33.9, 35, 4))
    box("brace", (2, 0, 263), (12, 15, 124), angle=radians(30))
    box("shelf", (12.48, 0, -17.7), (32.96, 160, 5), cradle=True)
    box("rear_tab", (-24, 0, -17.7), (40, 35, 5), cradle=True)
    box("tab_lip", (-34.25, 0, -13.2), (19.5, 10, 4), cradle=True)
    box("rear_left", (-2, 48.75, -0.1), (4, 62.5, 30.2), cradle=True)
    box("rear_right", (-2, -48.75, -0.1), (4, 62.5, 30.2), cradle=True)
    box("bridge", (-2, 0, 9.9), (4, 35, 10.2), cradle=True)
    box("upper_lip", (5.5, 0, 16.5), (19, 160, 3), cradle=True)
    return "\n".join(geoms)


def build(path, out):
    data = path.read_bytes()
    if sha256(data).hexdigest() != MESH_SHA256:
        raise ValueError("Expected the measured head mount OBJ")
    out.mkdir(parents=True)
    seat = rear_seat(visual(data, out))
    xml = f'''<mujoco model="tianji_head_mount">
  <compiler angle="radian"/>
  <asset>
    <material name="black_pla" rgba="0.105 0.11 0.12 1" specular="0.2" shininess="0.22"/>
    <mesh name="bracket" file="bracket.obj" inertia="shell"/>
  </asset>
  <default>
    <default class="bracket_collision">
      <geom type="box" density="500" group="3" contype="65535" conaffinity="65535" rgba="0 0 0 0"/>
    </default>
  </default>
  <worldbody>
    <body name="bracket">
      <geom name="bracket_visual" type="mesh" mesh="bracket" material="black_pla" group="2" contype="0" conaffinity="0" mass="0"/>
{collisions(seat)}
    </body>
  </worldbody>
</mujoco>
'''
    (out / "tianji_head_mount.xml").write_text(xml, encoding="utf-8")
    source = f"""Source: lab-printed head camera mount (PLA), measured CAD mesh.
Prepared with scripts/blender/make_tianji_head_mount.py in unienv-genesis.
Metres, Marvin base axes (+X forward, +Y left, +Z up); plate underside at z = 0.200.
The seat is the centre of the 153.4 x 14 mm pattern on the camera-facing rear plate.
Seat position: {vector(seat)}; rotation +40 degrees about Y (looking down).
The ZED 2i bottom thread datum is 21.8 mm forward and 15.1 mm down from this seat:
{vector(seat + ROT @ [21.8, 0, -15.1])}, same rotation. No hand-eye correction.
Authored collision boxes approximate the clamp, stem, brace and cradle, leaving
clearance for the rear connector. Black PLA finish and print density are estimates.
"""
    (out / "SOURCE.txt").write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    build(args.mesh, args.out)
