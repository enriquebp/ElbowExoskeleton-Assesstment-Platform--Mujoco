"""
Mock sensor streams for standalone development of this project, without
depending on the full synchronization_platform package.

Reuses the key lesson already learned: push_chunk(), not push_sample() --
push_sample dropped Delsys from 2000 Hz to ~130 Hz effective in the
original project.

For real multi-sensor fusion (Rokoko + Xsens + Delsys + Myontec) use
synchronization_platform directly; this module only mocks the 3 IMUs +
EMG needed for THIS project's kinematics/dynamics pipeline, to keep
exo_elbow_platform runnable on its own.

Usage:
    python src/sensors/mock_sensors.py --mode elbow      (default -- shoulder fixed)
    python src/sensors/mock_sensors.py --mode shoulder   (upper arm also moves)
"""

import argparse
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from pylsl import StreamInfo, StreamOutlet


def make_imu_outlet(name: str, source_id: str) -> StreamOutlet:
    info = StreamInfo(name, "Orientation", 4, 60, "float32", source_id)  # quaternion x,y,z,w @ 60Hz
    return StreamOutlet(info)


def make_emg_outlet(name: str, channel_count: int, rate: float, source_id: str) -> StreamOutlet:
    info = StreamInfo(name, "EMG", channel_count, rate, "float32", source_id)
    return StreamOutlet(info)


def run_mock_imus(mode: str = "elbow"):
    torso = make_imu_outlet("MockXsensTorso", "torso001")
    upper_arm = make_imu_outlet("MockXsensUpperArm", "upperarm001")
    forearm = make_imu_outlet("MockXsensForearm", "forearm001")

    print(f"Streaming 3 mock Xsens DOT IMUs at 60 Hz, mode='{mode}'. Ctrl+C to stop.")
    print("Elbow motion: a full 0 -> ~120 -> 0 deg flexion/extension cycle (period ~10.5s).")
    if mode == "shoulder":
        print("Shoulder motion: a full 0 -> ~90 -> 0 deg elevation cycle (period ~21s,")
        print("slower than the elbow so you can see both moving independently).")
    else:
        print("Shoulder: FIXED (this mode matches the earlier fixed-shoulder validation).")

    t0 = time.time()
    while True:
        t = time.time() - t0
        # Smooth 0 -> peak -> 0 sweeps (cosine ping-pong -- eases in/out at
        # the endpoints like a real joint, rather than a hard-cornered
        # triangle wave).
        elbow_deg = 60 * (1 - np.cos(t * 0.6))       # 0 -> 120 -> 0, period ~10.5s
        q_torso = [0.0, 0.0, 0.0, 1.0]

        if mode == "shoulder":
            shoulder_deg = 45 * (1 - np.cos(t * 0.3))  # 0 -> 90 -> 0, period ~21s
            q_upper_arm = R.from_euler('Z', shoulder_deg, degrees=True).as_quat().tolist()
        else:
            q_upper_arm = [0.0, 0.0, 0.0, 1.0]  # fixed -- matches the validated fixed-shoulder model

        # Elbow flexion is always relative to whatever the upper arm is
        # doing (R.from_euler is intrinsic to this call, so composing the
        # elbow rotation on top of the shoulder's current orientation
        # keeps elbow_deg meaning "flexion relative to the upper arm",
        # not "absolute world rotation").
        r_upper = R.from_quat(q_upper_arm)
        r_elbow_rel = R.from_euler('Z', elbow_deg, degrees=True)
        q_forearm = (r_upper * r_elbow_rel).as_quat().tolist()

        torso.push_sample(q_torso)
        upper_arm.push_sample(q_upper_arm)
        forearm.push_sample(q_forearm)
        time.sleep(1 / 60)


def run_mock_emg():
    emg = make_emg_outlet("MockDelsysEMG", 2, 2000, "delsys001")  # biceps, triceps only (matches exo's own sensing)
    print("Streaming mock 2-channel EMG at 2000 Hz via push_chunk. Ctrl+C to stop.")
    chunk_size = 20
    while True:
        chunk = np.random.normal(0, 0.05, size=(chunk_size, 2)).tolist()
        emg.push_chunk(chunk)
        time.sleep(chunk_size / 2000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["elbow", "shoulder"], default="elbow")
    args = parser.parse_args()

    import threading
    threading.Thread(target=run_mock_imus, kwargs={"mode": args.mode}, daemon=True).start()
    run_mock_emg()
