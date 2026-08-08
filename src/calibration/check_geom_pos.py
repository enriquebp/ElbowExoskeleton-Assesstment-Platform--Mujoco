"""
Minimal check: does MuJoCo's compiler preserve the geom pos exactly as
written in the XML, or does it silently transform it during compilation
(e.g. mesh auto-centering)? No calibration logic involved -- just load
and print, to isolate where the huge (~1m+) values are actually coming
from.

Usage:
    python -m src.calibration.check_geom_pos
"""

import mujoco
import os

MODEL_PATH = "models/exo_cad/mjcf/right_arm_with_exo.xml"

abs_path = os.path.abspath(MODEL_PATH)
print(f"Resolved absolute path: {abs_path}")
print(f"File exists: {os.path.exists(abs_path)}")
print(f"Last modified: {os.path.getmtime(abs_path)}")
print(f"File size: {os.path.getsize(abs_path)} bytes")
with open(abs_path, 'r', encoding='utf-8', errors='replace') as f:
    for lineno, line in enumerate(f, start=1):
        if 'exo_r_forearm_geom' in line or (lineno in (116, 117) and 'pos=' in line):
            print(f"  line {lineno}: {line.rstrip()}")
print()

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

for name in ["exo_r_upper_arm_geom", "exo_r_forearm_geom"]:
    gid = model.geom(name).id
    parent_id = model.geom_bodyid[gid]
    parent_name = model.body(parent_id).name
    print(f"{name}:")
    print(f"  parent body: {parent_name}")
    print(f"  model.geom_pos[gid]  = {model.geom_pos[gid]}")
    print(f"  model.geom_quat[gid] = {model.geom_quat[gid]}")
    print()

print("Compare the pos values above against what's written in the XML")
print("(models/exo_cad/mjcf/right_arm_with_exo.xml, search for the geom name).")
print("If they match what's in the XML file -> the compiler preserves pos as authored,")
print("and the bug is somewhere in the calibration script's state handling.")
print("If they DON'T match -> MuJoCo's compiler is transforming geom_pos during")
print("compilation (e.g. mesh centering), which changes the whole approach needed.")
