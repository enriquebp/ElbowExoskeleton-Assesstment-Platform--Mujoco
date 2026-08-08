"""
3D simulation view: real arm model + exo overlay, driven LIVE by the
same LSL IMU streams the control panel bridge uses (see
control_panel/panel_server.py's lsl_bridge_loop -- this viewer is just
another independent consumer of the same streams; LSL supports multiple
simultaneous subscribers).

Run this ALONGSIDE the sensors (either via the panel's "Start mock
sensors" button, or standalone with `python src/sensors/mock_sensors.py`
in another terminal) -- run from the project root:

    python -m viewer.mujoco_viewer --mode elbow      (default -- fixed shoulder)
    python -m viewer.mujoco_viewer --mode shoulder   (shoulder+elbow model)

If no IMU streams are found within a few seconds, falls back to a slow
idle sweep so you can still see the exo overlay and model geometry
without needing sensors running.
"""

import argparse
import json
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
from pylsl import StreamInlet, resolve_byprop

from src.kinematics.arm_kinematics import compute_joint_angles
from src.exo.exo_overlay import load_calibration, build_overlay_pieces, apply_overlay

MODEL_PATHS = {
    "elbow": "models/exo_cad/mjcf/right_arm_with_exo.xml",
    "shoulder": "models/exo_cad/mjcf/right_arm_shoulder_elbow_with_exo.xml",
}
ELBOW_RANGE = (0.0, 2.26893)      # radians, 0-130 deg
SHOULDER_RANGE = (-1.5708, 3.14159)  # radians, -90 to 180 deg
LIVE_STATE_FILE = "data/live_state.json"  # written by control_panel/panel_server.py (separate process)
LOAD_SPHERE_MIN_RADIUS = 0.001  # near-invisible at 0 kg
LOAD_SPHERE_MAX_RADIUS = 0.06   # at 10 kg
LOAD_SPHERE_MAX_KG = 10.0


def read_live_load_kg():
    """Best-effort read of the load slider's current value from the panel
    server -- a separate process, so this is polled from a small shared
    JSON file rather than shared memory. Returns 0 if the file doesn't
    exist yet (panel hasn't set a load) or can't be parsed (e.g. read
    mid-write -- rare, harmless, just keeps the previous value that frame)."""
    try:
        with open(LIVE_STATE_FILE) as f:
            return float(json.load(f).get("load_kg", 0.0))
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return None  # caller should keep the previous value


class ArmExoViewer:
    def __init__(self, mode: str = "elbow"):
        self.mode = mode
        model_path = MODEL_PATHS[mode]
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self._elbow_qadr = self.model.jnt_qposadr[self.model.joint("r_elbow_flex").id]
        if mode == "shoulder":
            self._shoulder_qadr = self.model.jnt_qposadr[self.model.joint("r_shoulder_elev").id]

        # Exo overlay pieces (upper_arm/forearm brackets, actuator housing):
        # rendered via a direct data.geom_xpos/xmat override every frame,
        # NOT via MuJoCo's compiled model.geom_pos/quat -- see
        # src/exo/exo_overlay.py for why. Calibrated values come from
        # calibration_state.json if calibrate_exo_alignment.py has been
        # run; otherwise falls back to reasonable analytical defaults.
        calibration = load_calibration()
        self._overlay_pieces = build_overlay_pieces(self.model, calibration)

        # Load indicator sphere (grows with the panel's load slider) --
        # only exists in the shoulder model for now (see the XML).
        try:
            self._load_sphere_gid = self.model.geom("load_indicator_sphere").id
        except KeyError:
            self._load_sphere_gid = None

    def set_elbow_flexion_deg(self, angle_deg: float):
        angle_rad = float(np.clip(np.radians(angle_deg), *ELBOW_RANGE))
        self.data.qpos[self._elbow_qadr] = angle_rad

    def set_shoulder_elevation_deg(self, angle_deg: float):
        angle_rad = float(np.clip(np.radians(angle_deg), *SHOULDER_RANGE))
        self.data.qpos[self._shoulder_qadr] = angle_rad

    def try_connect_live_streams(self, timeout=15):
        """timeout defaults to 15s (matches panel_server.py's bridge wait)
        -- was 5s, which could time out before mock_sensors.py's LSL
        outlets finished coming up if the viewer was launched right after
        (or nearly simultaneously with) starting sensors, especially via
        the panel's one-click "Launch 3D Viewer" button."""
        """Returns a callable that pulls the latest angle(s) from LSL, or
        None if the streams aren't available (caller should fall back to
        the idle sweep). In shoulder mode, returns (shoulder_deg, elbow_deg);
        in elbow mode, returns elbow_deg only."""
        print("Looking for live IMU streams (MockXsensTorso/UpperArm/Forearm)...")

        def find(name):
            streams = resolve_byprop("name", name, timeout=timeout)
            return StreamInlet(streams[0]) if streams else None

        inlet_torso = find("MockXsensTorso")
        inlet_upper = find("MockXsensUpperArm")
        inlet_fore = find("MockXsensForearm")
        if not all([inlet_torso, inlet_upper, inlet_fore]):
            print("No live streams found after 15s -- falling back to idle sweep animation.")
            print("If sensors were still starting up when you launched this viewer (e.g. clicked")
            print("'Launch 3D Viewer' right after 'Start mock sensors'), just close this window")
            print("and relaunch it -- streams should be up by then.")
            return None

        print("Connected to live IMU streams.")

        def pull_angles():
            q_torso, _ = inlet_torso.pull_sample(timeout=0.0)
            q_upper, _ = inlet_upper.pull_sample(timeout=0.0)
            q_fore, _ = inlet_fore.pull_sample(timeout=0.0)
            if q_torso is None or q_upper is None or q_fore is None:
                return None  # no new sample this frame, keep last pose
            angles = compute_joint_angles(np.array(q_torso), np.array(q_upper), np.array(q_fore))
            if self.mode == "shoulder":
                return angles["shoulder_elevation_deg"], angles["elbow_flexion_deg"]
            return angles["elbow_flexion_deg"]

        return pull_angles

    def run(self):
        pull_angles = self.try_connect_live_streams()
        mode_label = "LIVE (LSL)" if pull_angles is not None else "IDLE SWEEP (no sensors found)"
        print(f"\n>>> Model: {self.mode}   Mode: {mode_label} <<<\n")

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            t0 = time.time()
            last_elbow, last_shoulder = 20.0, 0.0
            last_print = 0.0
            while viewer.is_running():
                if pull_angles is not None:
                    result = pull_angles()
                    if result is not None:
                        if self.mode == "shoulder":
                            last_shoulder, last_elbow = result
                        else:
                            last_elbow = result
                else:
                    t = time.time() - t0
                    last_elbow = 40 + 35 * np.sin(t * 0.6)  # slow idle sweep, within real ROM
                    if self.mode == "shoulder":
                        last_shoulder = 45 * (1 - np.cos(t * 0.3))

                self.set_elbow_flexion_deg(last_elbow)
                if self.mode == "shoulder":
                    self.set_shoulder_elevation_deg(last_shoulder)

                # Print the current angle(s) once a second -- compare
                # directly against the panel's Kinematics tab to confirm
                # the viewer really is synced to the same data (rather
                # than just eyeballing the 3D motion). Also poll the load
                # slider at the same cadence (file read, no need to do
                # this every frame).
                now = time.time()
                if now - last_print > 1.0:
                    if self.mode == "shoulder":
                        print(f"[{mode_label}] shoulder={last_shoulder:6.1f} deg  elbow={last_elbow:6.1f} deg   "
                              f"(compare to the panel's Kinematics tab)")
                    else:
                        print(f"[{mode_label}] elbow_flexion = {last_elbow:6.1f} deg   "
                              f"(compare to the panel's Kinematics tab)")
                    last_print = now

                    if self._load_sphere_gid is not None:
                        kg = read_live_load_kg()
                        if kg is not None:
                            frac = min(kg / LOAD_SPHERE_MAX_KG, 1.0)
                            radius = LOAD_SPHERE_MIN_RADIUS + frac * (LOAD_SPHERE_MAX_RADIUS - LOAD_SPHERE_MIN_RADIUS)
                            # NOTE: unlike geom pos/quat (proven unreliable
                            # to change post-compile -- see exo_overlay.py),
                            # this size mutation has NOT been independently
                            # verified to update the render the same way.
                            # If the sphere doesn't visibly grow, this is
                            # the first place to investigate.
                            self.model.geom_size[self._load_sphere_gid][0] = radius

                mujoco.mj_forward(self.model, self.data)  # display-only: no physics stepping needed
                apply_overlay(self.data, self._overlay_pieces)  # re-seat exo pieces after forward kinematics
                viewer.sync()
                time.sleep(1 / 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["elbow", "shoulder"], default="elbow")
    args = parser.parse_args()
    print("Launching viewer with model:", MODEL_PATHS[args.mode])
    ArmExoViewer(mode=args.mode).run()
