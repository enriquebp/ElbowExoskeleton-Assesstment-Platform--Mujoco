"""
Shared exo-overlay rendering helper.

MuJoCo's mesh compiler does something to exo_r_upper_arm_geom's and
exo_r_forearm_geom's compiled pos/quat that doesn't match what's
authored in the XML (confirmed empirically -- see
src/calibration/isolated_mesh_test.py and the master document, section
5.5). Rather than fight that, every consumer that needs to RENDER these
overlay pieces (the viewer, and potentially others later) uses the same
robust technique already proven in calibrate_exo_alignment.py: read the
calibrated LOCAL pos/quat from calibration_state.json, and every frame,
compute the world-frame transform ourselves from the parent body's
current pose and write it directly into data.geom_xpos / data.geom_xmat
-- bypassing MuJoCo's compiled model.geom_pos/quat entirely for these
specific geoms.

This keeps calibration (done once, interactively) and rendering (done
every frame, everywhere the model is viewed) using the SAME source of
truth and the SAME transform logic, so what you calibrate is exactly
what you see, consistently, regardless of whatever MuJoCo's mesh
compiler does internally.
"""

import json
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

STATE_FILE = "src/calibration/calibration_state.json"

GEOM_MAP = {
    "upper_arm": "exo_r_upper_arm_geom",
    "forearm": "exo_r_forearm_geom",
    "actuator": "exo_r_actuator_housing",
}

# Fallback defaults if calibration_state.json doesn't exist yet (e.g. a
# fresh checkout that hasn't been calibrated) -- the original analytical
# guesses, identity rotation. Better than crashing or hiding the pieces.
DEFAULTS = {
    "upper_arm": {"pos": [-0.0498, -0.34642, -0.02043], "quat_wxyz": [1, 0, 0, 0]},
    "forearm": {"pos": [-0.01807, -0.18205, -0.00906], "quat_wxyz": [1, 0, 0, 0]},
    "actuator": {"pos": [0, 0, 0.03], "quat_wxyz": [1, 0, 0, 0]},
}


def load_calibration():
    """Returns {piece_name: {"pos": [...], "quat_wxyz": [...]}}, using
    calibration_state.json where available and DEFAULTS otherwise."""
    saved = {}
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            saved = json.load(f)
    result = {}
    for name, default in DEFAULTS.items():
        result[name] = saved.get(name, default)
    return result


def build_overlay_pieces(model, calibration):
    """Resolves gid / parent_body_id / local pos & rotation for each
    piece, ready to be applied every frame via apply_overlay()."""
    pieces = {}
    for name, geom_name in GEOM_MAP.items():
        try:
            gid = model.geom(geom_name).id
        except KeyError:
            continue  # this model doesn't have that overlay geom -- skip
        cal = calibration[name]
        w, x, y, z = cal["quat_wxyz"]
        pieces[name] = {
            "gid": gid,
            "parent_body_id": model.geom_bodyid[gid],
            "local_pos": np.array(cal["pos"], dtype=float),
            "local_rot": R.from_quat([x, y, z, w]),
        }
    return pieces


def apply_overlay(data, pieces):
    """Call every frame, AFTER mj_forward (which sets body poses), and
    BEFORE viewer.sync() / reading anything render-related."""
    for p in pieces.values():
        body_xpos = data.xpos[p["parent_body_id"]]
        body_xmat = data.xmat[p["parent_body_id"]].reshape(3, 3)
        world_pos = body_xpos + body_xmat @ p["local_pos"]
        body_rot = R.from_matrix(body_xmat)
        world_rot = body_rot * p["local_rot"]
        data.geom_xpos[p["gid"]] = world_pos
        data.geom_xmat[p["gid"]] = world_rot.as_matrix().flatten()
