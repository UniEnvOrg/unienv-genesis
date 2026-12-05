"""Build the high-fidelity-visual variants of the Sharpa Wave models: the same robot, drawn with Sharpa's textured meshes.

Sharpa publishes a high-fidelity model of the hand (``wave_01/sharpa_wave_high_fidelity`` in
https://github.com/sharpa-robotics/sharpa-urdf-usd-xml, Apache 2.0): 62 visual meshes per hand with the real hand's
materials (silver shell, grey pads, a base-colour texture). Its links and joints are those of the simplified model the
collection uses (``sharpa_wave/<side>_hand.xml``, from mujoco_menagerie), so its visuals can be hung on our bodies.

For every built model that carries a Sharpa hand this builds a high-fidelity variant (in memory, see
``_fr3_eef_mjcf.emit``) and writes the end effector models cut from it:

* ``eef/sharpa_hifi_<side>.xml`` (from the FR3 + Sharpa models)
* ``eef/tianji_sharpa_hifi_<side>.xml`` (from the Tianji + Sharpa model)

**Only what is drawn changes.** In a variant, each hand body

* loses its simplified visual geoms and gets the high-fidelity ones in their place (no contact, no mass), placed by the
  transform between the two models' link frames at the zero configuration;
* gets an explicit ``<inertial>`` with exactly the mass, centre and inertia MuJoCo compiled for it in the simplified
  model (there the visual geoms carry the mass, so removing them would otherwise change the dynamics);
* keeps every collision geom, joint, actuator and contact exclusion as it is.

The script checks this after building: same joints, same colliding geoms, and every body's mass, centre of mass and
inertia tensor equal to the simplified model's.

The meshes and one texture are copied to ``sharpa_wave/hifi/<side>/`` (the texture reduced to 1024 px: it holds flat
tones). Like every collection asset these are local files, not part of the git repository.

Run from the repository root (it builds the Sharpa models it needs):

    python scripts/build_sharpa_hifi_mjcf.py --source /path/to/sharpa-urdf-usd-xml

The robots take ``visual_fidelity="high"`` to load a variant (``robots.hands.sharpa.part``,
:class:`~unienv_genesis_collection.robots.franka_fr3_sharpa.FrankaFR3WithSharpa`, ``TianjiMarvinWithHand``).
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from _fr3_eef_mjcf import BUILT, compile_tree, emit, source

ROBOTS = pathlib.Path(__file__).resolve().parents[1] / "unienv_genesis_collection" / "assets" / "robots"
HIFI = ROBOTS / "sharpa_wave" / "hifi"
SIDES = ("left", "right")
TEXTURE_SIZE = 1024
#: Material attributes MuJoCo's classic material understands (the source's metallic / roughness layers are left out).
_MATERIAL_ATTRS = ("rgba", "specular", "shininess", "emission")
#: (model file, the side of the hand a body of it belongs to, given the body's name; None: not a hand body)
TARGETS = (
    ("franka_fr3_sharpa/fr3_sharpa_left.xml", lambda name: "left"),
    ("franka_fr3_sharpa/fr3_sharpa_right.xml", lambda name: "right"),
    ("tianji_marvin_sharpa/tianji_sharpa.xml", lambda name: name.split("_", 1)[0]),
)


def _fmt(values) -> str:
    return " ".join(f"{v:.9g}" for v in np.asarray(values, dtype=float).ravel())


def _body_frames(path: pathlib.Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every body's world position and rotation at the zero configuration."""
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return {m.body(i).name: (d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()) for i in range(1, m.nbody)}


class HandVisuals:
    """One side's high-fidelity visuals: where each mesh sits in our link frames, and the assets they need."""

    def __init__(self, source: pathlib.Path, side: str):
        self.side = side
        src_dir = source / "wave_01" / "sharpa_wave_high_fidelity" / f"{side}_sharpa_wave_high_fidelity"
        src_xml = src_dir / f"{side}_sharpa_wave.xml"
        if not src_xml.is_file():
            raise FileNotFoundError(f"{src_xml}: --source must be a checkout of sharpa-robotics/sharpa-urdf-usd-xml")
        root = ET.parse(src_xml).getroot()
        compiler = root.find("compiler")
        mesh_dir, tex_dir = src_dir / compiler.get("meshdir", ""), src_dir / compiler.get("texturedir", "")
        asset = root.find("asset")
        mesh_files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
        tex_files = {t.get("name"): t.get("file") for t in asset.findall("texture")}

        # the link frames of the two models differ by a fixed rotation per link; place each visual by it
        theirs, ours = _body_frames(src_xml), _body_frames(ROBOTS / "sharpa_wave" / f"{side}_hand.xml")
        if set(theirs) != set(ours):
            raise ValueError(f"{side}: the two models' links differ: {sorted(set(theirs) ^ set(ours))}")
        root_name = next(iter(ours))
        R_align = ours[root_name][1] @ theirs[root_name][1].T
        p_align = ours[root_name][0] - R_align @ theirs[root_name][0]
        self.frames = {}
        for name, (p, R) in theirs.items():
            p_o, R_o = ours[name]
            self.frames[name] = (R_o.T @ (R_align @ p + p_align - p_o), R_o.T @ R_align @ R)

        prefix = f"sharpa_hifi_{side}_"
        self.geoms: dict[str, list[dict]] = {}  # our standalone body name -> the geoms to hang on it
        used_meshes, used_materials = {}, {}
        for body in root.find("worldbody").iter("body"):
            p_rel, R_rel = self.frames[body.get("name")]
            for g in body.findall("geom"):
                if not (g.get("contype") == "0" and g.get("conaffinity") == "0"):
                    continue
                pos = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
                quat = np.array([float(v) for v in g.get("quat", "1 0 0 0").split()])
                R_g = np.zeros(9)
                mujoco.mju_quat2Mat(R_g, quat)
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, (R_rel @ R_g.reshape(3, 3)).ravel())
                attrs = {"name": prefix + g.get("name"), "type": "mesh", "mesh": prefix + g.get("mesh"), "contype": "0", "conaffinity": "0",
                         "group": "2", "density": "0", "pos": _fmt(p_rel + R_rel @ pos), "quat": _fmt(q)}
                if g.get("material") is not None:
                    attrs["material"] = prefix + g.get("material")
                    used_materials[g.get("material")] = None
                else:
                    attrs["rgba"] = g.get("rgba", "0.5 0.5 0.5 1")  # the source's default grey: the hand's soft pads
                used_meshes[g.get("mesh")] = mesh_files[g.get("mesh")]
                self.geoms.setdefault(body.get("name"), []).append(attrs)

        # copy what the visuals need: their meshes, and the base-colour texture at a size that suits its flat tones
        out = HIFI / side
        (out / "meshes").mkdir(parents=True, exist_ok=True)
        (out / "textures").mkdir(parents=True, exist_ok=True)
        self.assets: list[ET.Element] = []
        for name, file in used_meshes.items():
            shutil.copyfile(mesh_dir / file, out / "meshes" / file)
            self.assets.append(ET.Element("mesh", name=prefix + name, file=f"../sharpa_wave/hifi/{side}/meshes/{file}", inertia="shell"))
        textures = {}
        for mat in asset.findall("material"):
            if mat.get("name") not in used_materials:
                continue
            e = ET.Element("material", name=prefix + mat.get("name"))
            for attr in _MATERIAL_ATTRS:
                if mat.get(attr) is not None:
                    e.set(attr, mat.get(attr))
            rgb = next((layer.get("texture") for layer in mat.findall("layer") if layer.get("role") == "rgb"), mat.get("texture"))
            if rgb is not None:
                if rgb not in textures:
                    from PIL import Image

                    file = pathlib.Path(tex_files[rgb]).with_suffix(".png").name
                    Image.open(tex_dir / tex_files[rgb]).convert("RGB").resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS).save(out / "textures" / file)
                    textures[rgb] = ET.Element("texture", name=prefix + rgb, type="2d", file=f"../sharpa_wave/hifi/{side}/textures/{file}")
                    self.assets.append(textures[rgb])
                e.set("texture", prefix + rgb)
            self.assets.append(e)

    def standalone_name(self, body_name: str) -> str:
        """Our standalone model's name for a built model's hand body (the FR3 models drop the side prefix)."""
        return body_name if body_name.startswith(f"{self.side}_") else f"{self.side}_{body_name}"


def _inertia(m: mujoco.MjModel, i: int) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[i])
    R = R.reshape(3, 3)
    return R @ np.diag(m.body_inertia[i]) @ R.T


def build(target: str, side_of, visuals: dict[str, HandVisuals]) -> list[pathlib.Path]:
    src = pathlib.Path(target)
    root = source(target)
    low, _ = compile_tree(copy.deepcopy(root), target)
    root.set("model", root.get("model", src.stem) + "_hifi")
    root.insert(0, ET.Comment(f" Generated by scripts/build_sharpa_hifi_mjcf.py from {src.name}; do not edit by hand. "))
    asset = root.find("asset")

    hand_roots = [b for b in root.find("worldbody").iter("body") if b.get("name", "").endswith("hand_C_MC")]
    if not hand_roots:
        raise ValueError(f"{src}: no Sharpa hand found")
    n_added = 0
    for hand_root in hand_roots:
        vis = visuals[side_of(hand_root.get("name"))]
        asset.extend(vis.assets)
        for body in hand_root.iter("body"):
            name = body.get("name")
            i = low.body(name).id
            removed = [g for g in body.findall("geom") if g.get("class", "").endswith("visual")]
            for g in removed:
                body.remove(g)
            # the simplified visuals carried this link's mass: state what MuJoCo compiled from them
            if removed and body.find("inertial") is None and low.body_mass[i] > 0:
                body.insert(0, ET.Element("inertial", pos=_fmt(low.body_ipos[i]), quat=_fmt(low.body_iquat[i]), mass=_fmt([low.body_mass[i]]),
                                          diaginertia=_fmt(low.body_inertia[i])))
            for attrs in vis.geoms.get(vis.standalone_name(name), ()):
                body.append(ET.Element("geom", attrs))
                n_added += 1

    dst = str(src.with_name(src.stem + "_hifi.xml"))
    out = emit(root, dst)

    # the variant must be the same robot: same joints, same colliding geoms, same mass distribution
    high, _ = compile_tree(copy.deepcopy(BUILT[dst]), dst)
    assert (low.nq, low.nv, low.nu, low.nbody) == (high.nq, high.nv, high.nu, high.nbody), "the kinematic tree changed"
    assert [low.joint(j).name for j in range(low.njnt)] == [high.joint(j).name for j in range(high.njnt)]
    colliding = lambda m: sorted(  # noqa: E731
        (m.body(m.geom_bodyid[g]).name, int(m.geom_type[g]), tuple(np.round(m.geom_size[g], 9)), tuple(np.round(m.geom_pos[g], 9)))
        for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g])
    assert colliding(low) == colliding(high), "the colliding geoms changed"
    for i in range(low.nbody):
        j = high.body(low.body(i).name).id
        assert np.isclose(low.body_mass[i], high.body_mass[j], rtol=1e-7, atol=1e-12), f"mass of {low.body(i).name}"
        assert np.allclose(low.body_ipos[i], high.body_ipos[j], atol=1e-8), f"centre of mass of {low.body(i).name}"
        assert np.allclose(_inertia(low, i), _inertia(high, j), rtol=1e-6, atol=1e-12), f"inertia of {low.body(i).name}"
    print(f"{dst}: {n_added} high-fidelity visual geoms on {len(hand_roots)} hand(s); dynamics and collisions unchanged")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=pathlib.Path, required=True, help="a checkout of sharpa-robotics/sharpa-urdf-usd-xml")
    args = parser.parse_args()
    visuals = {side: HandVisuals(args.source, side) for side in SIDES}
    for target, side_of in TARGETS:
        build(target, side_of, visuals)
