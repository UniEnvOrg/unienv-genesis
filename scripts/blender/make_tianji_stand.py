"""Build the Tianji stand: an approximate mobile pedestal under the Tianji Marvin's base, for renders and simulation.

Run headless with Blender (tested with 5.3), or with Blender as a Python module (``bpy``)::

    blender -b --factory-startup --python scripts/blender/make_tianji_stand.py [-- --detail figure]
    python scripts/blender/make_tianji_stand.py [--detail figure] [--height METRES]

Then upload it with the other collection assets (needs write access to the org)::

    hf upload UniEnvOrg/unienv_genesis_collection_assets \
        unienv_genesis_collection/assets/robots/tianji_marvin_stand robots/tianji_marvin_stand --repo-type dataset

:func:`unienv_genesis_collection.robots.arms.tianji_marvin.stand_part` mounts it (``TianjiMarvin(..., stand=True)``).

The height comes from a lab measurement; the rest is approximate, first made for the UCMA paper. A deck plate the
base flange sits on (0.5 mm below the flange face), a canvas apron over a steel pedestal core, and a chassis on four
casters, the floor ``--height`` metres below the base. Everything is in the robot's base frame (metres, +X toward
the table, +Z up), and it keeps clear of the arms: above z = -0.20 m it stays within |x| <= 0.15 m and |y| <= 0.20 m.

Writes ``unienv_genesis_collection/assets/robots/tianji_marvin_stand/``:

* ``tianji_stand.xml``: one jointless body at the origin (the base frame), as a robot part to mount on the base. Visual
  geoms (group 2, no contacts) draw one OBJ per finish; collision geoms (group 3) are the un-bevelled shapes the
  visuals are built from: boxes for the deck, ballast and chassis, one convex hull per caster, and the apron as convex
  hulls of horizontal bands (``collision/``), so contacts never depend on mesh decomposition. They have every collision
  bit (contype / conaffinity 0xFFFF), so they meet every geom that collides with anything.
* ``stand_<finish>.obj`` and the generated textures (no third-party assets): the apron's base colour and the nameplate
  are on the MJCF materials; ``stand.json`` lists each finish with its PBR values (linear albedo, roughness,
  metalness) and maps (the apron's normal and occlusion-roughness-metalness maps) for renderers that use them.

``--detail figure`` builds the apron at the resolution of the paper's figures (4x the triangles of the default).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from math import cos, pi, sin
from pathlib import Path

import bpy  # first: with Blender as a module, bmesh is importable only after bpy
import bmesh  # noqa: I001
import numpy as np
from mathutils import Quaternion, Vector
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "unienv_genesis_collection" / "assets" / "robots" / "tianji_marvin_stand"

LAB_HEIGHT = 1.240  # metres, floor to mounting plane (2026-12-16)
FLOOR = -LAB_HEIGHT
MOUNT = -0.0005  # 0.5 mm below the robot's annular flange face

DECK_THICKNESS = 0.026

DECK_BOTTOM = MOUNT - DECK_THICKNESS

SKIRT_TOP = DECK_BOTTOM + 0.002
HEM_CLEARANCE = 0.174

CLEARANCE_Z, CLEARANCE_XY = -0.20, (0.15, 0.20)

TAU = 2 * pi

FINISHES = {
    "anodized": ((0.046, 0.051, 0.059), 0.32, 1.0),
    "zinc": ((0.56, 0.59, 0.61), 0.32, 1.0),
    "fasteners": ((0.39, 0.415, 0.43), 0.26, 1.0),
    "powdercoat": ((0.048, 0.053, 0.061), 0.42, 0.0),
    "polymer": ((0.025, 0.027, 0.031), 0.37, 0.0),
    "rubber": ((0.019, 0.019, 0.020), 0.72, 0.0),
    "canvas": ((1.0, 1.0, 1.0), 0.84, 0.0),
    "nameplate": ((1.0, 1.0, 1.0), 0.47, 0.0),
}

MAPS = {
    "canvas": {"albedo_texture": "canvas_albedo.png", "normal_texture": "canvas_normal_gl.png",
               "arm_texture": "canvas_orm.png"},
    "nameplate": {"albedo_texture": "nameplate_albedo.png"},
}

FOLDS = (
    (0.026, 0.042, 0.018, -0.010, 0.23), (0.103, 0.082, 0.018, 0.011, 0.04),
    (0.168, 0.184, 0.023, 0.016, 0.11), (0.235, 0.250, 0.016, -0.009, 0.35),
    (0.313, 0.293, 0.026, 0.020, 0.0), (0.381, 0.371, 0.014, 0.021, 0.02),
    (0.409, 0.429, 0.019, -0.013, 0.12), (0.480, 0.470, 0.026, 0.005, 0.3),
    (0.578, 0.565, 0.024, 0.014, 0.00), (0.615, 0.638, 0.018, -0.014, 0.16),
    (0.651, 0.686, 0.021, 0.018, 0.05), (0.721, 0.711, 0.020, -0.010, 0.28),
    (0.778, 0.796, 0.024, 0.016, 0.10), (0.872, 0.898, 0.018, 0.016, 0.00),
    (0.946, 0.929, 0.016, -0.011, 0.18),
)

#: The apron's (columns, rows) per detail setting.
APRON_RESOLUTION = {"standard": (184, 74), "figure": (368, 148)}
DETAIL = "standard"
#: The apron's collision: convex hulls of this many horizontal bands.
APRON_BANDS = 8
#: Collision shapes collected while building: (name, ("box", centre, size) | ("hull", points)).
COLLISION = []


def collide_box(name, centre, size):
    COLLISION.append((name, ("box", tuple(centre), tuple(size))))


def caster_hull(objects):
    """One convex hull over a caster's parts (their un-bevelled meshes, in the world frame)."""
    bpy.context.view_layer.update()
    points = [tuple(o.matrix_world @ v.co) for o in objects if o.type == "MESH" for v in o.data.vertices]
    COLLISION.append((f"caster_{sum(n.startswith('caster') for n, _ in COLLISION)}", ("hull", points)))


def apron_hulls():
    """The apron's outer surface, sampled on its own parametrisation, as convex hulls of overlapping bands."""
    us = [j / 256 for j in range(256)]
    for k in range(APRON_BANDS):
        ts = np.linspace(k / APRON_BANDS, (k + 1) / APRON_BANDS, 6)
        points = [skirt_point(u, float(t))[0] for t in ts for u in us]
        COLLISION.append((f"apron_{k}", ("hull", points)))


def png(path, samples):
    Image.fromarray(np.uint8(np.clip(samples * 255 + 0.5, 0, 255))).save(path)


def textures(out):
    """Generate the portable maps directly: marled plain weave and a printed serial label."""
    rng = np.random.default_rng(696)
    w, h = 4096, 1536
    yarn_u, yarn_v = 960, 360
    u = ((np.arange(w, dtype=np.float32) + 0.5) / w)[None, :]
    v = (1 - (np.arange(h, dtype=np.float32) + 0.5) / h)[:, None]
    warp = u * yarn_u + 0.075 * np.sin(TAU * (4 * v + 19 * u)) + 0.034 * np.sin(TAU * 119 * v)
    weft = v * yarn_v + 0.09 * np.sin(TAU * (23 * u + 3 * v)) + 0.034 * np.sin(TAU * 167 * u)
    # Alternate which yarn lies on top at every crossing. The grid is periodic across the rear seam.
    along_u = (0.5 - 0.5 * np.cos(TAU * weft)) ** 1.9
    along_v = (0.5 - 0.5 * np.cos(TAU * warp)) ** 1.9
    over = np.sin(pi * warp) * np.sin(pi * weft)
    height = np.maximum(along_u * (0.68 + 0.30 * over), along_v * (0.68 - 0.30 * over))
    fibre = rng.standard_normal((h, w), dtype=np.float32)
    marl = rng.uniform(-1, 1, yarn_v)[np.floor(weft).astype(int) % yarn_v] * np.sin(TAU * (47 * u + 9 * v))
    marl += rng.uniform(-1, 1, yarn_u)[np.floor(warp).astype(int) % yarn_u] * np.sin(TAU * (11 * u + 27 * v))
    mottle = sum(np.sin(TAU * (a * u + b * v) + p) for a, b, p in
                 [(3, 7, 0.4), (8, -3, 1.9), (17, 13, 2.4), (29, -8, 4.2), (68, 21, 1.3), (81, -47, 2.0)])
    colour = 1 + 0.031 * marl + 0.046 * (height - 0.55) + 0.022 * fibre + 0.009 * mottle

    def stripe(axis, center, width):
        return np.exp(-((axis - center) / width) ** 2)

    # Turned seam allowances and dash-shaped lock stitching near the upper and lower edges.
    stitches_u = (0.5 + 0.5 * np.cos(TAU * u * 448)) ** 0.9
    stitches_v = (0.5 + 0.5 * np.cos(TAU * v * 160)) ** 0.9
    rows = sum(stripe(v, c, 0.0014) for c in (0.020, 0.039, 0.955))
    cols = stripe(u, 0.006, 0.00033) + stripe(u, 0.994, 0.00033)
    stitching = rows * stitches_u + cols * stitches_v
    binding = stripe(v, 0.003, 0.018) + stripe(u, 0, 0.004) + stripe(u, 1, 0.004)
    colour = colour * (1 - 0.11 * binding) + 0.16 * stitching
    rgb = np.array((0.514, 0.503, 0.488), dtype=np.float32)
    png(out / MAPS["canvas"]["albedo_texture"], colour[..., None] * rgb)

    height = 0.000083 * height + 0.000008 * np.tanh(fibre) + 0.00011 * stitching
    # PNG rows run down; tangent-space +Y runs up in OpenGL, so flip the row derivative.
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * (w / (2 * 1.68))
    dy = -(np.roll(height, -1, 0) - np.roll(height, 1, 0)) * (h / (2 * (SKIRT_TOP - (FLOOR + HEM_CLEARANCE))))
    normal = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    png(out / MAPS["canvas"]["normal_texture"], 0.5 + 0.5 * normal / np.linalg.norm(normal, axis=-1, keepdims=True))
    ao = 0.945 + 0.045 * np.clip(0.5 + height / 0.00018, 0, 1)
    rough = 0.835 + 0.017 * np.tanh(marl) + 0.014 * np.tanh(fibre)
    png(out / MAPS["canvas"]["arm_texture"], np.stack((ao, rough, np.zeros_like(rough)), axis=-1))

    im = Image.new("RGB", (768, 218), (42, 48, 52))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((12, 12, 755, 205), radius=15, outline=(113, 123, 126), width=3)
    draw.rectangle((40, 45, 49, 172), fill=(139, 165, 172))
    draw.text((73, 45), "TJ / MP-01", fill=(216, 224, 226), font=ImageFont.load_default(size=62))
    draw.text((75, 126), "MOBILE PEDESTAL", fill=(184, 196, 199), font=ImageFont.load_default(size=31))
    for k in range(17):
        x = 605 + 6 * k
        draw.rectangle((x, 52, x + (k % 3 + 1), 144 + (k % 2) * 12), fill=(147, 158, 160))
    im.save(out / MAPS["nameplate"]["albedo_texture"])


def principled(name, colour, roughness, metalness):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*colour, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metalness
    return mat, bsdf


def stand_materials(out):
    mats = {}
    for name, finish in FINISHES.items():
        mat, bsdf = principled(name, *finish)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for usage, png_name in MAPS.get(name, {}).items():
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(str(out / png_name))
            if usage == "albedo_texture":
                links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                tex.image.colorspace_settings.name = "Non-Color"
                if usage == "normal_texture":
                    normal = nodes.new("ShaderNodeNormalMap")
                    links.new(tex.outputs["Color"], normal.inputs["Color"])
                    links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
                else:
                    ora = nodes.new("ShaderNodeSeparateColor")
                    links.new(tex.outputs["Color"], ora.inputs["Color"])
                    links.new(ora.outputs["Green"], bsdf.inputs["Roughness"])
                    links.new(ora.outputs["Blue"], bsdf.inputs["Metallic"])
        mats[name] = mat
    return mats


def active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def mesh(name, verts, faces, mat, uvs=None, smooth=False):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    uv_data = data.uv_layers.new(name="UVMap").data
    for face in data.polygons:
        face.use_smooth = smooth
        if uvs is not None:
            coords = uvs[face.index]
        else:
            # Face projection for solid finishes; textured surfaces supply an explicit unwrap.
            i, j = [a for a in range(3) if a != max(range(3), key=lambda a: abs(face.normal[a]))]
            coords = [(0.5 + verts[k][i], 0.5 + verts[k][j]) for k in face.vertices]
        for idx, coord in zip(face.loop_indices, coords):
            uv_data[idx].uv = coord
    return obj


def bevel(obj, radius, segments=3):
    if radius:
        mod = obj.modifiers.new("Edge radii", "BEVEL")
        mod.width, mod.segments = radius, segments
        mod.harden_normals = True
        normals = obj.modifiers.new("Face-weighted shading", "WEIGHTED_NORMAL")
        normals.keep_sharp = True
    return obj


def box(name, loc, size, mat, radius=0.001, yaw=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.object
    obj.name, obj.dimensions = name, size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.rotation_euler.z = yaw
    obj.data.materials.append(mat)
    for face in obj.data.polygons:
        face.use_smooth = True
    return bevel(obj, radius, 4)


def turned(name, at, profile, mat, *, sections=48, closed=False, rotation=None):
    """Lathe a (radius, height[, hexagonal]) profile from bottom-out to top-in.

    On an open profile the first/last loops are filled; closed profiles form rings.
    Hexagonal inner loops give the fasteners actual recessed socket wells.
    """
    verts, faces, uvs = [], [], []
    n = sections
    for r, z, *shape in profile:
        for j in range(n):
            a = TAU * j / n
            radius = r if not shape else r * cos(pi / 6) / cos((a + pi / 6) % (pi / 3) - pi / 6)
            p = Vector((radius * cos(a), radius * sin(a), z))
            verts.append(tuple(rotation @ p + Vector(at) if rotation else p + Vector(at)))
    rows = len(profile) if closed else len(profile) - 1
    length = [0.0]
    for k in range(rows):
        r0, z0 = profile[k][:2]
        r1, z1 = profile[(k + 1) % len(profile)][:2]
        length.append(length[-1] + np.hypot(r1 - r0, z1 - z0))
    for k in range(rows):
        a, b = k * n, (k + 1) % len(profile) * n
        v, vv = length[k] / length[-1], length[k + 1] / length[-1]
        for j in range(n):
            jj = (j + 1) % n
            faces.append((a + j, a + jj, b + jj, b + j))
            u, uu = j / n, (j + 1) / n
            uvs.append(((u, v), (uu, v), (uu, vv), (u, vv)))
    if not closed:
        # Fan triangulation handles the collinear runs at the bottom of a hex socket.
        for row, sign in ((0, -1), (rows, 1)):
            z = profile[row][1]
            center = Vector((0, 0, z))
            c = len(verts)
            verts.append(tuple((rotation @ center if rotation else center) + Vector(at)))
            for j in range(n):
                jj = (j + sign) % n
                faces.append((c, row * n + j, row * n + jj))
                uvs.append(((0.5, 0.5), *[(0.5 + 0.48 * cos(TAU * k / n), 0.5 + 0.48 * sin(TAU * k / n))
                                          for k in (j, jj)]))
    obj = mesh(name, verts, faces, mat, uvs, smooth=True)
    if not closed:
        for face in list(obj.data.polygons)[rows * n:]:
            face.use_smooth = False
    return obj


def socket(at, r, height, mats, *, rotation=None, washer=True):
    if washer:
        turned("Ground washer", at, [(r * 1.28, 0), (r * 1.34, 0.00045),
                                     (r * 1.34, 0.0011), (r * 1.27, 0.0016)],
               mats["zinc"], sections=32, rotation=rotation)
    z = 0.0014 if washer else 0
    turned("Recessed socket screw", at, [(r * 0.92, z), (r, z + height * 0.14), (r, z + height * 0.81),
                                        (r * 0.89, z + height), (r * 0.59, z + height, "hex"),
                                        (r * 0.52, z + height * 0.88, "hex"), (r * 0.52, z + height * 0.35, "hex")],
           mats["fasteners"], sections=36, rotation=rotation)


def rounded_section(xf, xb, hy, r, u):
    """Even arc-length samples of a rounded rectangle, starting at its rear seam, CCW."""
    q = r * pi / 2
    d = xf - xb - 2 * r
    s = (u % 1.0) * (4 * (hy - r) + 2 * d + 4 * q)
    spans = ((hy - r, xb, 0, 0, -1, -1, 0), (q, xb + r, -hy + r, pi),
             (d, xb + r, -hy, 1, 0, 0, -1), (q, xf - r, -hy + r, 1.5 * pi),
             (2 * (hy - r), xf, -hy + r, 0, 1, 1, 0), (q, xf - r, hy - r, 0),
             (d, xf - r, hy, -1, 0, 0, 1), (q, xb + r, hy - r, 0.5 * pi),
             (hy - r, xb, hy - r, 0, -1, -1, 0))
    for length, x, y, *shape in spans:
        if s < length:
            if len(shape) == 1:
                a = shape[0] + s / r
                nx, ny = cos(a), sin(a)
                return x + r * nx, y + r * ny, nx, ny
            dx, dy, nx, ny = shape
            return x + s * dx, y + s * dy, nx, ny
        s -= length
    return xb, 0, -1, 0


def skirt_point(u, t):
    # Stay narrow through the swept-arm volume, then let the lower skirt spread
    # over the rear-biased chassis. Smoothstep has no kink at the clearance line.
    # Keep the flare at the same fractions of the apron as in the original
    # 671.5 mm drop. Only its vertical extent changes with pedestal height.
    hem = FLOOR + HEM_CLEARANCE
    z_line = SKIRT_TOP + (hem - SKIRT_TOP) * t
    spread = max(0.0, min(1.0, (0.6715 * t - 0.1905) / 0.460))
    spread = spread * spread * (3 - 2 * spread)
    x, y, nx, ny = rounded_section(0.132 + 0.032 * spread, -0.132 - 0.183 * spread,
                                    0.181 + 0.094 * spread, 0.023 + 0.030 * spread, u)
    belly = 0.006 * sin(pi * t)
    pull = (1 - np.exp(-14 * t)) * (0.51 + 0.63 * t)
    d = belly + 0.0023 * sin(TAU * (10 * u + 0.4 * t)) * np.exp(-11 * t)
    for a, b, width, strength, onset in FOLDS:
        s = max(0.0, (t - onset) / (1 - onset))
        center = a + (b - a) * t + 0.0035 * sin(pi * t + 19 * a) * sin(pi * t)
        lobe = ((u - center + 0.5) % 1 - 0.5) / (width * (0.70 + 0.50 * t))
        d += strength * pull * s ** 0.43 * (np.exp(-lobe**2) - 0.30 * np.exp(-((lobe + 1.05) / 0.95)**2))
    # Local gathering beneath the clamping rail, plus one soft transport crease.
    gather = (1 - np.exp(-24 * t)) * np.exp(-((t - 0.072) / 0.097)**2)
    for cent, width, strength in ((0.32, 0.021, 0.008), (0.373, 0.017, 0.012), (0.433, 0.013, -0.007),
                                  (0.571, 0.019, 0.008), (0.652, 0.022, 0.010), (0.88, 0.018, 0.009)):
        d += strength * gather * np.exp(-((u - cent + 0.044 * t) / width)**2)
    center = 0.439 + 0.24 * (u - 0.47) + 0.018 * sin(TAU * 3 * u)
    fold = (t - center) / 0.020
    d += 0.011 * np.exp(-((u - 0.44) / 0.22)**4) * (np.exp(-fold**2) - 0.60 * np.exp(-((fold - 1.17) / 0.88)**2))
    # Ease the upper gathers so the fabric stays inside the 300 × 400 mm envelope.
    d *= 0.64 + 0.36 * spread
    z = (z_line + (1 - t) ** 8 * (0.0031 * sin(TAU * 6 * u) + 0.0014 * cos(TAU * 11 * u))
         + t**3 * (0.007 * sin(TAU * (3 * u + 0.18)) + 0.0045 * sin(TAU * (7 * u - 0.3))))
    return (x + nx * d, y + ny * d, z), (nx, ny)


def apron(mat):
    n, rows = APRON_RESOLUTION[DETAIL]
    samples = [skirt_point(j / n, k / rows) for k in range(rows + 1) for j in range(n)]
    verts = [p for p, _ in samples] + [(x - 0.00145 * nx, y - 0.00145 * ny, z) for (x, y, z), (nx, ny) in samples]
    count = len(samples)
    faces, uvs = [], []
    for k in range(rows):
        v, vv = 1 - k / rows, 1 - (k + 1) / rows
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            face = (a, a + n, b + n, b)
            faces.extend((face, tuple(i + count for i in reversed(face))))
            u, uu = j / n, (j + 1) / n
            uv = ((u, v), (u, vv), (uu, vv), (uu, v))
            uvs.extend((uv, uv[::-1]))
    # Give the turned edges their own UV width instead of collapsing the rim tangents.
    for k, v, vv in ((0, 1.0, 0.997), (rows, 0.0, 0.003)):
        for j in range(n):
            a, b = k * n + j, k * n + (j + 1) % n
            u, uu = j / n, (j + 1) / n
            face, uv = (a, b, b + count, a + count), ((u, v), (uu, v), (uu, vv), (u, vv))
            faces.append(face if k == 0 else face[::-1])
            uvs.append(uv if k == 0 else uv[::-1])
    mesh("Tailored canvas apron", verts, faces, mat, uvs, smooth=True)

    # Rounded turnback at the lower hem. Use the same yarn coordinates as the apron.
    m, verts, faces, uvs = 10, [], [], []
    for j in range(n):
        (x, y, z), (nx, ny) = skirt_point(j / n, 0.997)
        for i in range(m):
            a = TAU * i / m
            r = 0.00215 * cos(a) - 0.0009
            verts.append((x + r * nx, y + r * ny, z + 0.0026 * sin(a)))
    for j in range(n):
        a, b = j * m, (j + 1) % n * m
        u, uu = j / n, (j + 1) / n
        for i in range(m):
            ii = (i + 1) % m
            v, vv = 0.002 + 0.014 * i / m, 0.002 + 0.014 * (i + 1) / m
            faces.append((a + i, b + i, b + ii, a + ii))
            uvs.append(((u, v), (uu, v), (uu, vv), (u, vv)))
    mesh("Turned canvas hem", verts, faces, mat, uvs, smooth=True)


def fork_cheek(at, yaw, side, mat):
    """A pressed-steel cheek with a broad crown and a radiused axle end."""
    outline = [(-0.037, 0.104), (0.021, 0.104), (0.022, 0.094), (0.009, 0.084),
               (-0.009, 0.064), (-0.014, 0.044), (-0.019, 0.034), (-0.027, 0.030),
               (-0.035, 0.032), (-0.042, 0.039), (-0.045, 0.051), (-0.044, 0.067),
               (-0.039, 0.087)]
    outline.reverse()  # counterclockwise in the XZ plane
    ca, sa = cos(yaw), sin(yaw)
    verts = [(at[0] + ca * x - sa * y, at[1] + sa * x + ca * y, FLOOR + z)
             for y in (side * 0.0225 - 0.0019, side * 0.0225 + 0.0019) for x, z in outline]
    n = len(outline)
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    faces += [(j, j + n, (j + 1) % n + n, (j + 1) % n) for j in range(n)]
    bevel(mesh("Pressed caster cheek", verts, faces, mat, smooth=True), 0.0014, 4)


def caster(x, y, yaw, brake, mats):
    zinc, rubber, polymer = (mats[k] for k in ("zinc", "rubber", "polymer"))
    ca, sa = cos(yaw), sin(yaw)

    def local(xx, yy, z):
        return x + ca * xx - sa * yy, y + sa * xx + ca * yy, z

    def block(name, xx, yy, z, size, mat, r=0.0015):
        return box(name, local(xx, yy, z), size, mat, r, yaw)

    box("Caster mounting plate", (x, y, FLOOR + 0.124), (0.076, 0.061, 0.006), zinc, 0.002)
    for xx in (x - 0.028, x + 0.028):
        for yy in (y - 0.022, y + 0.022):
            socket((xx, yy, FLOOR + 0.121), 0.0033, 0.0029, mats, rotation=Quaternion((1, 0, 0), pi), washer=False)
    turned("Swivel bearing race", (x, y, FLOOR + 0.101), [(0.022, 0), (0.026, 0.002), (0.027, 0.004),
           (0.027, 0.008), (0.026, 0.009), (0.026, 0.010), (0.027, 0.011), (0.027, 0.014),
           (0.025, 0.016), (0.023, 0.020)], zinc)
    block("Fork crown", -0.007, 0, FLOOR + 0.100, (0.057, 0.0488, 0.0065), zinc, 0.0028)
    for side in (-1, 1):
        fork_cheek((x, y), yaw, side, zinc)
    # Wheel axle is local Y. The cardinal vertices of the tread meet FLOOR exactly.
    axis = Quaternion((0, 0, 1), yaw) @ Quaternion((1, 0, 0), -pi / 2)
    axle = local(-0.029, 0, FLOOR + 0.045)
    tyre = [(0.030, -0.0178), (0.037, -0.0178), (0.0405, -0.0172), (0.0425, -0.0159),
            (0.0442, -0.0134), (0.0448, -0.0105), (0.045, -0.0075), (0.045, 0.0075),
            (0.0448, 0.0105), (0.0442, 0.0134), (0.0425, 0.0159), (0.0405, 0.0172),
            (0.037, 0.0178), (0.030, 0.0178)]
    turned("Moulded rubber tyre", axle, tyre, rubber, sections=72, closed=True, rotation=axis)
    hub = [(0.011, -0.0204), (0.0134, -0.0196), (0.020, -0.0158), (0.0278, -0.0158),
           (0.0296, -0.0179), (0.032, -0.0182), (0.033, -0.0158), (0.033, 0.0158),
           (0.032, 0.0182), (0.0296, 0.0179), (0.0278, 0.0158), (0.020, 0.0158),
           (0.0134, 0.0196), (0.011, 0.0204)]
    turned("Recessed nylon hub", axle, hub, polymer, sections=56, rotation=axis)
    for side in (-1, 1):
        spin = axis if side == 1 else axis @ Quaternion((1, 0, 0), pi)
        at = local(-0.029, side * 0.02425, axle[2])
        socket(at, 0.0068, 0.0034, mats, rotation=spin)
    if brake:
        block("Brake cam", -0.020, 0, FLOOR + 0.094, (0.039, 0.038, 0.010), polymer)
        block("Toe brake", -0.050, 0, FLOOR + 0.097, (0.038, 0.035, 0.008), polymer, 0.0027)
        for j in range(5):
            block("Pedal grip", -0.037 - j * 0.0055, 0, FLOOR + 0.1012, (0.0017, 0.028, 0.0012), polymer, 0.00055)


def cut_pocket(deck, tool):
    active(deck)
    mod = deck.modifiers.new("Machined recess", "BOOLEAN")
    mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", tool
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)


def build_stand(m):
    black, zinc, coat = (m[k] for k in ("anodized", "zinc", "powdercoat"))
    # The annular flange face at z=0 seats visually flush. Its projecting bolt
    # ends are embedded in the deck rather than defining the mounting datum.
    deck = box("Direct-mount anodized deck", (0, 0, MOUNT - DECK_THICKNESS / 2),
               (0.294, 0.394, DECK_THICKNESS), black, radius=0)
    collide_box("deck", (0, 0, MOUNT - DECK_THICKNESS / 2), (0.294, 0.394, DECK_THICKNESS))
    bolt_floor = MOUNT - 0.008
    for x in (-0.112, 0, 0.112):
        for y in (-0.163, 0.163):
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.0118, depth=0.030,
                                                location=(x, y, bolt_floor + 0.015))
            cut_pocket(deck, bpy.context.object)
            socket((x, y, bolt_floor), 0.0066, 0.0051, m)

    # Inset the equipment ID so it does not project into the arm clearance.
    label_x, label_floor = 0.112, MOUNT - 0.0036
    cut_pocket(deck, box("Label pocket cutter", (label_x, 0, label_floor + 0.006),
                         (0.031, 0.113, 0.012), black, radius=0))
    for face in deck.data.polygons:
        face.use_smooth = True
    bevel(deck, 0.00145, 3)
    box("Identification plate backing", (label_x, 0, label_floor + 0.00120),
        (0.030, 0.112, 0.0024), zinc, 0.00047)
    z = label_floor + 0.00243
    mesh("Printed equipment ID", [(label_x + 0.0135, -0.047, z), (label_x + 0.0135, 0.047, z),
                                 (label_x - 0.0135, 0.047, z), (label_x - 0.0135, -0.047, z)],
         [(0, 1, 2, 3)], m["nameplate"], [((0, 0), (1, 0), (1, 1), (0, 1))])
    for y in (-0.051, 0.051):
        turned("Label rivet", (label_x, y, z), [(0.0016, 0), (0.0016, 0.0004), (0.0011, 0.00075)], zinc, sections=20)

    # Hidden load path: a narrow steel core, lower gusset housing and ballast.
    # The canvas is captured just under the deck and is not load bearing.
    box("Apron clamping rail", (0, 0, DECK_BOTTOM - 0.0025), (0.267, 0.367, 0.011), coat, 0.003)
    core_bottom, core_top = FLOOR + 0.183, DECK_BOTTOM + 0.004
    box("Welded pedestal core", (0, 0, (core_bottom + core_top) / 2),
        (0.191, 0.235, core_top - core_bottom), coat, 0.005)
    box("Lower reinforcement housing", (-0.053, 0, FLOOR + 0.303), (0.263, 0.316, 0.235), coat, 0.005)
    ballast_z, chassis_z = FLOOR + 0.166, FLOOR + 0.146
    box("Ballast and reinforcement", (-0.118, 0, ballast_z), (0.385, 0.405, 0.047), coat, 0.0045)
    collide_box("ballast", (-0.118, 0, ballast_z), (0.385, 0.405, 0.047))
    for k, y in enumerate((-0.253, 0.253)):
        box("Longitudinal chassis rail", (-0.094, y, chassis_z), (0.560, 0.072, 0.044), coat, 0.004)
        collide_box(f"chassis_rail_{k}", (-0.094, y, chassis_z), (0.560, 0.072, 0.044))
    for k, x in enumerate((-0.267, 0.106)):
        box("Welded chassis crossmember", (x, 0, chassis_z), (0.065, 0.445, 0.044), coat, 0.004)
        collide_box(f"chassis_crossmember_{k}", (x, 0, chassis_z), (0.065, 0.445, 0.044))
    for x in (-0.287, 0.057):
        for y in (-0.172, 0.172):
            socket((x, y, FLOOR + 0.189), 0.0057, 0.0045, m)
    for x, y, angle, brake in ((0.108, -0.253, 2.94, True), (0.108, 0.253, 3.49, True),
                               (-0.292, -0.253, -0.56, False), (-0.292, 0.253, 0.65, False)):
        before = set(bpy.data.objects)
        caster(x, y, angle, brake, m)
        caster_hull([o for o in bpy.data.objects if o not in before])
    apron(m["canvas"])


def project_beveled_uvs(obj):
    """Planar islands for solid finishes; don't depend on Bevel's interpolated UVs."""
    data = obj.data
    uv_data = data.uv_layers.active.data
    for face in data.polygons:
        axis = max(range(3), key=lambda i: round(abs(face.normal[i]), 6))
        u, v = [(1, 2), (2, 0), (0, 1)][axis]
        sign = 1 if face.normal[axis] >= 0 else -1
        for idx, vertex in zip(face.loop_indices, face.vertices):
            co = data.vertices[vertex].co
            uv_data[idx].uv = (0.5 + sign * 0.5 * co[u], 0.5 + 0.5 * co[v])


def export_parts(mats, out):
    """Freeze modifiers, group by finish, and verify frame/triangle budget before export."""
    parts = []
    for name, mat in mats.items():
        objects = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.materials[0] == mat]
        for obj in objects:
            if obj.modifiers:
                active(obj)
                for mod in list(obj.modifiers):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                project_beveled_uvs(obj)
        active(objects[0])
        for obj in objects[1:]:
            obj.select_set(True)
        if len(objects) > 1:
            bpy.ops.object.join()
        obj = bpy.context.object
        obj.name = "stand_" + name
        parts.append(obj)

    all_points, triangles = [], 0
    for obj in parts:
        obj.data.calc_loop_triangles()
        triangles += len(obj.data.loop_triangles)
        all_points.extend(tuple(obj.matrix_world @ v.co) for v in obj.data.vertices)
    points = np.asarray(all_points)
    lo, hi = points.min(0), points.max(0)
    upper = points[points[:, 2] >= CLEARANCE_Z]
    assert lo[0] >= -0.40 and hi[0] < 0.20 and max(-lo[1], hi[1]) <= 0.38, (lo, hi)
    assert abs(lo[2] - FLOOR) < 1e-6 and abs(hi[2] - MOUNT) < 1e-6, (lo, hi)
    assert np.all(np.abs(upper[:, :2]) <= CLEARANCE_XY), "Deck or skirt exceeds arm clearance"
    assert triangles <= 400_000, triangles

    manifest = []
    for name, obj in zip(mats, parts):
        filename = obj.name + ".obj"
        active(obj)
        result = bpy.ops.wm.obj_export(filepath=str(out / filename), check_existing=False,
                                       forward_axis="Y", up_axis="Z", export_selected_objects=True,
                                       export_uv=True, export_normals=True, export_materials=False,
                                       export_triangulated_mesh=True, export_smooth_groups=True)
        if "FINISHED" not in result or not (out / filename).is_file():
            raise RuntimeError(f"OBJ export failed: {filename}")
        colour, roughness, metalness = FINISHES[name]
        manifest.append(dict(name=name, obj=filename, albedo=colour, roughness=roughness, metalness=metalness,
                             **MAPS.get(name, {})))
    (out / "stand.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Stand: {triangles:,} triangles, bounds {lo.round(5)} to {hi.round(5)} m", flush=True)


def hull_object(name, points):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(Vector(p))
    result = bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
    junk = {g for g in result["geom_interior"] + result["geom_unused"] if isinstance(g, bmesh.types.BMVert)}
    junk |= {v for v in bm.verts if not v.link_faces}
    if junk:
        bmesh.ops.delete(bm, geom=list(junk), context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    data = bpy.data.meshes.new(name)
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def export_collision(out):
    """Write the hulls (``collision/<name>.obj``); check that every shape keeps the arms' clearance."""
    (out / "collision").mkdir()
    for name, (kind, *data) in COLLISION:
        if kind == "box":
            (cx, cy, cz), (sx, sy, sz) = data
            points = [(cx + a * sx / 2, cy + b * sy / 2, cz + c * sz / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        else:
            points = data[0]
        p = np.asarray(points)
        upper = p[p[:, 2] >= CLEARANCE_Z]
        assert np.all(np.abs(upper[:, :2]) <= np.asarray(CLEARANCE_XY) + 1e-6), f"{name} exceeds the arm clearance"
        assert p[:, 2].max() <= MOUNT + 1e-6 and p[:, 2].min() >= FLOOR - 1e-6, f"{name} leaves the stand's height: z {p[:, 2].min():.6f} to {p[:, 2].max():.6f}"
        if kind != "hull":
            continue
        obj = hull_object("collision_" + name, points)
        active(obj)
        result = bpy.ops.wm.obj_export(filepath=str(out / "collision" / f"{name}.obj"), check_existing=False,
                                       forward_axis="Y", up_axis="Z", export_selected_objects=True, export_uv=False,
                                       export_normals=False, export_materials=False, export_triangulated_mesh=True)
        if "FINISHED" not in result:
            raise RuntimeError(f"OBJ export failed: collision/{name}.obj")


def srgb(c):
    """Display (sRGB) value of a linear colour channel, as MJCF colours are given."""
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def write_mjcf(out):
    """``tianji_stand.xml``: the visual meshes with their finishes, and the collision shapes."""
    f = lambda v: " ".join(f"{x:.6g}" for x in v)  # noqa: E731
    assets, geoms = [], []
    for name, (colour, roughness, metalness) in FINISHES.items():
        albedo = MAPS.get(name, {}).get("albedo_texture")
        if albedo:
            assets.append(f'    <texture name="{name}" type="2d" file="{albedo}"/>')
        rgba = (1, 1, 1, 1) if albedo else (*(srgb(c) for c in colour), 1)
        shine, spec = (1 - roughness) ** 2, 0.5 if metalness else 0.25
        assets.append(f'    <material name="{name}" rgba="{f(rgba)}" specular="{spec:g}" shininess="{shine:.3g}"'
                      + (f' texture="{name}"' if albedo else "") + "/>")
        # Shell inertia: some finishes are open surfaces (the nameplate is one quad); the body's mass is given anyway.
        assets.append(f'    <mesh name="stand_{name}" file="stand_{name}.obj" inertia="shell"/>')
        geoms.append(f'      <geom name="stand_{name}" class="stand_visual" mesh="stand_{name}" material="{name}"/>')
    for name, (kind, *data) in COLLISION:
        if kind == "box":
            centre, size = data
            geoms.append(f'      <geom name="{name}" class="stand_collision" type="box" pos="{f(centre)}" '
                         f'size="{f([s / 2 for s in size])}"/>')
        else:
            assets.append(f'    <mesh name="collision_{name}" file="collision/{name}.obj"/>')
            geoms.append(f'      <geom name="{name}" class="stand_collision" type="mesh" mesh="collision_{name}"/>')
    xml = "\n".join([
        '<mujoco model="tianji_stand">',
        "  <!-- Built by scripts/blender/make_tianji_stand.py (unienv-genesis): an approximate mobile pedestal under the",
        "       Tianji Marvin's base. Its frame is the robot's base frame; the floor is at",
        f"       z = {FLOOR:g} m. -->",
        '  <compiler angle="radian"/>',
        "  <default>",
        '    <default class="stand_visual">',
        '      <geom type="mesh" group="2" contype="0" conaffinity="0" density="0"/>',
        "    </default>",
        '    <default class="stand_collision">',
        # Every collision bit, as Genesis's primitives have: the hands mark their geoms with their own bits (Sharpa's
        # palm is contype 2 / conaffinity 6), and the stand must meet them all.
        '      <geom group="3" density="0" contype="65535" conaffinity="65535" rgba="0.45 0.5 0.55 0.3"/>',
        "    </default>",
        "  </default>",
        "  <asset>", *assets, "  </asset>",
        "  <worldbody>",
        '    <body name="stand">',
        # Fixed under a fixed base: the mass only has to be plausible (a steel chassis with ballast).
        '      <inertial pos="-0.06 0 -0.55" mass="60" diaginertia="3.2 3.0 1.1"/>',
        *geoms,
        "    </body>",
        "  </worldbody>",
        "  <custom>",
        '    <numeric name="mount_pos" data="0 0 0"/>',
        '    <numeric name="mount_quat" data="1 0 0 0"/>',
        "  </custom>",
        "</mujoco>",
        ""])
    (out / "tianji_stand.xml").write_text(xml, encoding="utf-8")


def build(out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    COLLISION.clear()
    textures(out)
    mats = stand_materials(out)
    build_stand(mats)
    apron_hulls()
    export_parts(mats, out)
    export_collision(out)
    write_mjcf(out)
    source = f"""The Tianji stand: an approximate mobile pedestal for the Tianji Marvin. Built procedurally, textures included,
by scripts/blender/make_tianji_stand.py in unienv-genesis (first made for the UCMA paper's figures). No third-party assets.
Frame: origin on the mounting plane for the metal base mount, metres, +X toward the table, +Z up. Floor at z = {FLOOR:.3f} m.
The user's lab measurement on 2026-12-16 was {LAB_HEIGHT:.3f} m from floor to mounting plane. Other dimensions are estimates.
The core and canvas apron span the deck and chassis. Apron collision bands follow the canvas; ballast, chassis boxes
and caster hulls are positioned relative to the floor. The deck and its collision box stay fixed.
"""
    (out / "SOURCE.txt").write_text(source, encoding="utf-8")


def main():
    global DETAIL, FLOOR
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--height", type=float, default=LAB_HEIGHT,
                        help="floor to mounting plane in metres (default: %(default)s)")
    parser.add_argument("--detail", choices=tuple(APRON_RESOLUTION), default="standard",
                        help="the apron's mesh resolution (figure: as in the paper's figures, 4x the triangles)")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: the collection's assets)")
    args = parser.parse_args(argv)
    if not np.isfinite(args.height) or args.height <= 0:
        parser.error("--height must be a positive, finite distance in metres")
    FLOOR = -args.height
    DETAIL = args.detail
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tianji_stand-", dir=args.out.parent) as work:
        stage = Path(work) / args.out.name
        stage.mkdir()
        build(stage)
        if args.out.exists():
            shutil.rmtree(args.out)
        stage.rename(args.out)
    print(f"Wrote {args.out}: {len(COLLISION)} collision shapes", flush=True)


if __name__ == "__main__":
    main()
