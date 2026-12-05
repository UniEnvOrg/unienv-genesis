"""Build every robot model of the collection: the arms, and the end effectors to mount on them at run time.

Writes, under ``unienv_genesis_collection/assets/robots``:

* ``franka_fr3_arm/fr3_arm.xml`` (``_fr3_eef_mjcf.write_arm_model``) and ``tianji_marvin_arms/`` (the Tianji's two arms,
  ``build_tianji_arms_mjcf.py``);
* ``eef/<hand>.xml``: each end effector as mounted on the FR3 flange (``build_fr3_<hand>_mjcf.py``; the Franka Hand and
  the Robotiq 2F-85 from their source models ``franka_fr3_hand/fr3_hand.xml`` / ``franka_fr3_robotiq_2f85/...``);
* ``eef/tianji_<hand>[_<variant>]_<side>.xml``: each end effector as mounted inline on the Tianji's ``Link7``
  (``build_tianji_hand_mjcf.py``; the Tianji's own Wuji hand from its source model ``tianji_marvin_ccs_696/...``), the
  Wuji 2 IPC variant (``build_tianji_wuji2_fold_mjcf.py``) and, given ``--sharpa-source``, Sharpa's high-fidelity
  variants (``build_sharpa_hifi_mjcf.py``).

The build scripts assemble each end effector on its arm as a merged model in memory (``_fr3_eef_mjcf.emit``; the Tianji
models are built from the FR3 ones) and write only the end effector cut from it (``build_eef_mjcf.py``).
``--leap-source`` also converts the upstream LEAP Hand v2 Adv model (``leap_v2_adv/<side>/<side>_hand.xml``).

Run from the repository root:

    python scripts/build_robot_models.py [--leap-source PATH] [--sharpa-source PATH]

``--leap-source``: a checkout of https://github.com/leap-hand/LEAP_Hand_V2_Adv_API (see ``leap_v2_adv/SOURCE.txt``);
``--sharpa-source``: a checkout of https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.
"""

from __future__ import annotations

import argparse
import importlib
import pathlib

import _fr3_eef_mjcf as M
import build_eef_mjcf as E


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--leap-source", type=pathlib.Path, help="a checkout of LEAP_Hand_V2_Adv_API")
    parser.add_argument("--sharpa-source", type=pathlib.Path, help="a checkout of sharpa-urdf-usd-xml")
    args = parser.parse_args()

    print(M.write_arm_model())
    import build_tianji_arms_mjcf

    print(*build_tianji_arms_mjcf.build(), sep="\n")

    if args.leap_source is not None:
        import build_fr3_leap_mjcf

        for side in ("left", "right"):
            print(build_fr3_leap_mjcf.build_hand(args.leap_source.resolve() / "leap_v2" / "leap_v2", side))

    builders = M._builders()
    for prefix in ("franka_fr3_", "tianji_marvin_"):
        for rel, (module, func, fargs) in builders.items():
            if rel.startswith(prefix) and rel not in M.BUILT:
                print(*getattr(importlib.import_module(module), func)(*fargs), sep="\n")
        if prefix == "franka_fr3_":
            for rel in M.SOURCE_FILES:  # end effectors of the source models
                print(*E.emit_eef(M.source(rel), rel), sep="\n")

    import build_tianji_wuji2_fold_mjcf

    print(*build_tianji_wuji2_fold_mjcf.build(), sep="\n")
    if args.sharpa_source is not None:
        import build_sharpa_hifi_mjcf as H

        visuals = {side: H.HandVisuals(args.sharpa_source, side) for side in H.SIDES}
        for target, side_of in H.TARGETS:
            print(*H.build(target, side_of, visuals), sep="\n")


if __name__ == "__main__":
    main()
