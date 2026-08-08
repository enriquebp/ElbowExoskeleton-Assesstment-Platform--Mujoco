"""
Run this ONCE after cloning the repo and installing dependencies.

MuJoCo's <include>/<mesh> paths in the model XML files are absolute (this
is a MuJoCo/XML limitation, not a design choice -- relative paths are
resolved against the compiler's meshdir, and this project's models need
two DIFFERENT base directories: the MyoSuite install location, and this
project's own STL folder). Those paths are specific to the machine they
were last edited on, so a fresh clone needs them repointed once before
anything will load.

This script finds:
  1. Your MyoSuite install location (via `import myosuite`)
  2. This project's own root (via this script's location)
...and rewrites every model XML's <include>/<mesh> paths accordingly.

Usage (from the project root, with the conda env active):
    python setup_paths.py
"""

import os
import re
import sys
from xml.sax.saxutils import escape

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "exo_cad", "mjcf")
STL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "exo_cad", "stl")

MODEL_FILES = [
    "right_arm_with_exo.xml",
    "right_arm_shoulder_elbow_with_exo.xml",
    "bilateral_elbow_with_exo.xml",  # kept for future bilateral work, patched too for consistency
]


def find_myosuite_dir():
    try:
        import myosuite
    except ImportError:
        print("ERROR: myosuite is not importable in this environment.")
        print("Activate the exo_elbow_platform conda env first: conda activate exo_elbow_platform")
        sys.exit(1)
    return os.path.dirname(os.path.abspath(myosuite.__file__)).replace("\\", "/")


def patch_file(path, myosuite_dir, stl_dir):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    original = content

    # 1) MyoSuite include/compiler paths -- anything pointing at
    #    .../myosuite/simhive/myo_sim(...) gets repointed to this
    #    machine's actual install location.
    myo_sim_base = f"{myosuite_dir}/simhive/myo_sim"
    content = re.sub(
        r'(file|meshdir|texturedir)="[^"]*?/myosuite/simhive/myo_sim([^"]*)"',
        lambda m: f'{m.group(1)}="{escape(myo_sim_base + m.group(2))}"',
        content,
    )

    # 2) This project's own exo CAD STL paths -- anything pointing at
    #    .../exo_elbow_platform/models/exo_cad/stl/<filename> gets
    #    repointed to this checkout's actual location.
    content = re.sub(
        r'file="[^"]*?/models/exo_cad/stl/([^"/]+)"',
        lambda m: f'file="{escape(stl_dir.replace(chr(92), "/"))}/{m.group(1)}"',
        content,
    )

    if content != original:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return True
    return False


def main():
    myosuite_dir = find_myosuite_dir()
    print(f"MyoSuite install found at: {myosuite_dir}")
    print(f"Project STL directory:     {STL_DIR}")
    print()

    if not os.path.isdir(STL_DIR) or not os.listdir(STL_DIR):
        print(f"WARNING: {STL_DIR} looks empty. Download the real Penn Figueroa Lab")
        print("elbow_exoskeleton STL files there first (see README.md, 'Exo CAD files').")
        print()

    for fname in MODEL_FILES:
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f"skip (not found): {fname}")
            continue
        changed = patch_file(path, myosuite_dir, STL_DIR)
        print(f"{'patched' if changed else 'already up to date'}: {fname}")

    print()
    print("Done. Sanity-check with:")
    print('  python -c "import mujoco; m = mujoco.MjModel.from_xml_path(')
    print('      \'models/exo_cad/mjcf/right_arm_with_exo.xml\'); print(\'bodies:\', m.nbody)"')


if __name__ == "__main__":
    main()
