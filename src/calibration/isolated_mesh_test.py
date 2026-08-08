"""
Isolated test: does MuJoCo transform geom pos/quat for THIS mesh even in
a minimal standalone model with nothing else going on? If yes, it's a
property of the mesh/compiler. If no, something about the full
right_arm_with_exo.xml model (includes, defaults, compiler flags) is
causing it.

Usage:
    python -m src.calibration.isolated_mesh_test
"""

import mujoco

AUTHORED_POS = "-0.01807 -0.18205 -0.00906"
AUTHORED_QUAT = "1 0 0 0"

xml = f'''
<mujoco model="isolated_test">
  <asset>
    <mesh name="test_mesh_original" file="C:/Users/eba/Documents/_Frunhofer IPA &amp; IFF/03_Students/2026/OmnivEXO/exo_elbow_platform/models/exo_cad/stl/forearm_linkage_assembly.stl" scale="0.001 0.001 0.001"/>
    <mesh name="test_mesh_recentered" file="C:/Users/eba/Documents/_Frunhofer IPA &amp; IFF/03_Students/2026/OmnivEXO/exo_elbow_platform/models/exo_cad/stl/forearm_linkage_assembly_recentered.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="test_body" pos="0 0 0">
      <geom name="test_geom_original" type="mesh" mesh="test_mesh_original"
            pos="{AUTHORED_POS}" quat="{AUTHORED_QUAT}"/>
      <geom name="test_geom_recentered" type="mesh" mesh="test_mesh_recentered"
            pos="{AUTHORED_POS}" quat="{AUTHORED_QUAT}"/>
    </body>
  </worldbody>
</mujoco>
'''

model = mujoco.MjModel.from_xml_string(xml)
gid = model.geom("test_geom_original").id
gid2 = model.geom("test_geom_recentered").id

print("Authored pos: ", AUTHORED_POS)
print("Authored quat:", AUTHORED_QUAT)
print()
print("--- ORIGINAL (un-recentered) STL ---")
print("model.geom_pos[gid]  =", model.geom_pos[gid])
print("model.geom_quat[gid] =", model.geom_quat[gid])
print()
print("--- RECENTERED STL (the fix) ---")
print("model.geom_pos[gid2]  =", model.geom_pos[gid2])
print("model.geom_quat[gid2] =", model.geom_quat[gid2])
print()
if abs(model.geom_pos[gid2][0] - (-0.01807)) < 1e-4:
    print("=> FIX CONFIRMED. The recentered STL's geom_pos now matches the authored value.")
    print("   Root cause was the STL itself: it was exported still positioned at its")
    print("   original SolidWorks assembly location instead of at its own local origin.")
else:
    print("=> Still doesn't match -- theory was wrong, need to dig further.")


