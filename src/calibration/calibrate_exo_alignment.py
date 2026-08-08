"""
Interactive calibration: nudge the real exo CAD geometry's position AND
rotation live in the MuJoCo viewer until it visually seats correctly on
the elbow, then print the final pos/quat to paste into
models/exo_cad/mjcf/right_arm_with_exo.xml.

Usage (run from the project root):
    python -m src.calibration.calibrate_exo_alignment --body upper_arm
    python -m src.calibration.calibrate_exo_alignment --body forearm
    python -m src.calibration.calibrate_exo_alignment --body both

--body both loads BOTH pieces at once so you can check concentricity at
the elbow (do the two pieces' pivot points actually line up with each
other and with the real joint axis?) -- press N to switch which piece
the keyboard controls; the currently active one is shown in the console.

Controls (printed on launch):
    N               -> switch which piece is being edited (only in --body both)
    Arrow keys      -> translate in the body's local X/Y plane
    Page Up/Down    -> translate in Z
    Q/E             -> rotate about local X
    ,/.             -> rotate about local Y (was A/D -- A collided with the
                       viewer's own native geom-group visibility toggle,
                       which fired at the same time and hid part of the model)
    Z/C             -> rotate about local Z
    -  /  =         -> halve / double the translation step
    [  /  ]         -> decrease / increase the rotation step
    T / F / S / B   -> camera preset: Top / Front / Side / Bottom
    P               -> print current pos/quat for ALL loaded pieces
    Esc             -> close the viewer
"""

import argparse
import json
import os
import numpy as np
import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R

MODEL_PATH = "models/exo_cad/mjcf/right_arm_with_exo.xml"
STATE_FILE = "src/calibration/calibration_state.json"  # autosaved progress, survives restarts

GEOM_MAP = {
    "upper_arm": "exo_r_upper_arm_geom",
    "forearm": "exo_r_forearm_geom",
    "actuator": "exo_r_actuator_housing",
}

# GLFW key codes (stable constants) -- mujoco.viewer's key_callback passes these.
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_PAGE_UP, KEY_PAGE_DOWN = 266, 267
KEY_N = ord('N')  # switch active piece -- Tab is reserved by the viewer's own UI toggle, doesn't reach us
KEY_MINUS, KEY_EQUAL = 45, 61       # - and = (i.e. the + key without shift)
KEY_LBRACKET, KEY_RBRACKET = 91, 93  # [ and ]
KEY_COMMA, KEY_PERIOD = 44, 46       # replaces A/D for Y-axis rotation (A collided with the viewer's own shortcuts)
KEY_T, KEY_F, KEY_S, KEY_B = ord('T'), ord('F'), ord('S'), ord('B')  # camera view presets

# Camera presets: (azimuth_deg, elevation_deg). Distance/lookat are left
# as whatever the user currently has (only the viewing ANGLE changes),
# so switching views doesn't yank the camera away from wherever you've
# zoomed/panned to.
CAMERA_PRESETS = {
    KEY_T: (90, -89),   # Top: looking straight down
    KEY_F: (90, 0),     # Front
    KEY_S: (0, 0),      # Side (lateral)
    KEY_B: (90, 89),    # Bottom: looking straight up
}


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(pieces):
    out = {}
    for name, p in pieces.items():
        q = p["local_rot"].as_quat()  # xyzw
        out[name] = {
            "pos": p["local_pos"].tolist(),
            "quat_wxyz": [q[3], q[0], q[1], q[2]],
        }
    with open(STATE_FILE, "w") as f:
        json.dump(out, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--body", choices=list(GEOM_MAP.keys()) + ["both"], required=True)
    parser.add_argument("--elbow-deg", type=float, default=45.0,
                         help="Fixed elbow angle to pose the arm at while calibrating")
    parser.add_argument("--step-mm", type=float, default=5.0,
                         help="Translation step size in mm per key press (default 5mm; try 2.5 for finer control)")
    parser.add_argument("--step-deg", type=float, default=5.0,
                         help="Rotation step size in degrees per key press")
    args = parser.parse_args()
    step_pos = args.step_mm / 1000.0  # mm -> m
    step_rot_deg = args.step_deg

    target_names = list(GEOM_MAP.keys()) if args.body == "both" else [args.body]

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    jid = model.joint("r_elbow_flex").id
    qadr = model.jnt_qposadr[jid]
    data.qpos[qadr] = np.radians(args.elbow_deg)
    mujoco.mj_forward(model, data)

    # Per-piece calibration state -- resume from calibration_state.json if
    # it exists (from a previous session), otherwise start from the
    # XML's current pos/quat.
    saved = load_state()
    pieces = {}
    for name in target_names:
        geom_name = GEOM_MAP[name]
        gid = model.geom(geom_name).id
        if name in saved:
            pos = np.array(saved[name]["pos"], dtype=float)
            w, x, y, z = saved[name]["quat_wxyz"]
            rot = R.from_quat([x, y, z, w])
            resumed = True
            # Sanity check: a calibration offset should never be more than
            # ~30 cm (these are small brackets near a joint) -- if the
            # saved value is way bigger, it's corrupted (e.g. world-frame
            # coordinates accidentally saved as local at some point) and
            # must be discarded, not resumed from.
            if np.linalg.norm(pos) > 0.5:
                print(f"[{name}] WARNING: saved value in {STATE_FILE} looks corrupted "
                      f"(magnitude {np.linalg.norm(pos):.2f} m, way too large for a local "
                      f"offset) -- discarding it and starting from the XML default instead.")
                pos = model.geom_pos[gid].copy().astype(float)
                w, x, y, z = model.geom_quat[gid]
                rot = R.from_quat([x, y, z, w])
                resumed = False
        else:
            pos = model.geom_pos[gid].copy().astype(float)
            w, x, y, z = model.geom_quat[gid]
            rot = R.from_quat([x, y, z, w])
            resumed = False
        pieces[name] = {
            "gid": gid,
            "parent_body_id": model.geom_bodyid[gid],
            "local_pos": pos,
            "local_rot": rot,
        }
        if resumed:
            print(f"[{name}] resumed from {STATE_FILE}")
    active = target_names[0]

    print(f"Calibrating: {', '.join(target_names)}  (elbow posed at {args.elbow_deg} deg)")
    print("pos/quat shown are LOCAL to each geom's parent body (r_humerus or r_ulna_radius_hand).")
    print()
    print("Controls:")
    if len(target_names) > 1:
        print("  N               : switch which piece is being edited (currently:", active, ")")
    print("  Arrow keys      : translate local X/Y")
    print("  Page Up/Down    : translate local Z")
    print("  Q/E             : rotate about local X")
    print("  ,/.             : rotate about local Y")
    print("  Z/C             : rotate about local Z")
    print("  -  /  =         : halve / double the translation step (currently:", round(step_pos * 1000, 2), "mm)")
    print("  [  /  ]         : decrease / increase the rotation step by 1 deg (currently:", step_rot_deg, "deg)")
    print("  P               : print current pos/quat for ALL loaded pieces")
    print("  T/F/S/B         : camera view -- Top / Front / Side / Bottom")
    print("  Esc             : quit  (progress is auto-saved to", STATE_FILE, "after every change)")
    print()

    def print_all():
        for name, p in pieces.items():
            q = p["local_rot"].as_quat()  # xyzw
            marker = " <-- active" if name == active else ""
            print(f'  [{name}] pos="{p["local_pos"][0]:.5f} {p["local_pos"][1]:.5f} {p["local_pos"][2]:.5f}" '
                  f'quat="{q[3]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}"{marker}')

    def rotate_active(axis, deg):
        p = pieces[active]
        delta = R.from_rotvec(np.radians(deg) * np.array(axis, dtype=float))
        p["local_rot"] = delta * p["local_rot"]

    def apply_all_transforms():
        for p in pieces.values():
            body_xpos = data.xpos[p["parent_body_id"]]
            body_xmat = data.xmat[p["parent_body_id"]].reshape(3, 3)
            world_pos = body_xpos + body_xmat @ p["local_pos"]
            body_rot = R.from_matrix(body_xmat)
            world_rot = body_rot * p["local_rot"]
            data.geom_xpos[p["gid"]] = world_pos
            data.geom_xmat[p["gid"]] = world_rot.as_matrix().flatten()

    def key_callback(keycode):
        nonlocal active, step_pos, step_rot_deg
        print(f"[debug] key received: {keycode}")
        p = pieces[active]
        moved = True
        # The actuator housing is a cylinder centered ON the real elbow
        # axis -- concentric by construction. It only needs to slide
        # along that axis (Z) to clear the bone; X/Y translation and any
        # rotation would just knock it off-axis for no benefit. Lock
        # those controls for this piece so it can't accidentally end up
        # decentered.
        locked_to_z = (active == "actuator")

        if keycode == KEY_N and len(target_names) > 1:
            idx = target_names.index(active)
            active = target_names[(idx + 1) % len(target_names)]
            print(f"[active piece: {active}]")
            moved = False
        elif keycode == KEY_MINUS:
            step_pos = max(step_pos / 2, 0.0001)
            print(f"[translation step: {step_pos * 1000:.3f} mm]")
            moved = False
        elif keycode == KEY_EQUAL:
            step_pos = min(step_pos * 2, 0.1)
            print(f"[translation step: {step_pos * 1000:.3f} mm]")
            moved = False
        elif keycode == KEY_LBRACKET:
            step_rot_deg = max(step_rot_deg - 1, 0.5)
            print(f"[rotation step: {step_rot_deg} deg]")
            moved = False
        elif keycode == KEY_RBRACKET:
            step_rot_deg = min(step_rot_deg + 1, 45)
            print(f"[rotation step: {step_rot_deg} deg]")
            moved = False
        elif keycode == KEY_UP:
            if locked_to_z:
                print("[actuator is locked to its own axis -- use Page Up/Down only]")
                moved = False
            else:
                p["local_pos"][1] += step_pos
        elif keycode == KEY_DOWN:
            if locked_to_z:
                print("[actuator is locked to its own axis -- use Page Up/Down only]")
                moved = False
            else:
                p["local_pos"][1] -= step_pos
        elif keycode == KEY_LEFT:
            if locked_to_z:
                print("[actuator is locked to its own axis -- use Page Up/Down only]")
                moved = False
            else:
                p["local_pos"][0] -= step_pos
        elif keycode == KEY_RIGHT:
            if locked_to_z:
                print("[actuator is locked to its own axis -- use Page Up/Down only]")
                moved = False
            else:
                p["local_pos"][0] += step_pos
        elif keycode == KEY_PAGE_UP:
            p["local_pos"][2] += step_pos
        elif keycode == KEY_PAGE_DOWN:
            p["local_pos"][2] -= step_pos
        elif keycode == ord('Q'):
            if not locked_to_z:
                rotate_active([1, 0, 0], step_rot_deg)
            else:
                moved = False
        elif keycode == ord('E'):
            if not locked_to_z:
                rotate_active([1, 0, 0], -step_rot_deg)
            else:
                moved = False
        elif keycode == KEY_COMMA:
            if not locked_to_z:
                rotate_active([0, 1, 0], step_rot_deg)
            else:
                moved = False
        elif keycode == KEY_PERIOD:
            if not locked_to_z:
                rotate_active([0, 1, 0], -step_rot_deg)
            else:
                moved = False
        elif keycode == ord('Z'):
            if not locked_to_z:
                rotate_active([0, 0, 1], step_rot_deg)
            else:
                moved = False
        elif keycode == ord('C'):
            if not locked_to_z:
                rotate_active([0, 0, 1], -step_rot_deg)
            else:
                moved = False
        elif keycode == ord('P'):
            moved = False
        elif keycode in CAMERA_PRESETS:
            az, el = CAMERA_PRESETS[keycode]
            viewer.cam.azimuth = az
            viewer.cam.elevation = el
            print(f"[camera: azimuth={az} elevation={el}]")
            moved = False
        else:
            moved = False

        if moved:
            apply_all_transforms()
        print_all()
        save_state(pieces)  # autosave every keypress -- progress survives closing/restarting

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        print("Starting pos/quat:")
        print_all()
        apply_all_transforms()
        while viewer.is_running():
            mujoco.mj_forward(model, data)  # updates body poses (e.g. if elbow angle changes)
            apply_all_transforms()          # re-apply our geom overrides AFTER forward kinematics
            viewer.sync()


if __name__ == "__main__":
    main()

