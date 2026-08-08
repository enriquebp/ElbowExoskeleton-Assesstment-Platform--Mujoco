"""
Control panel server for exo_elbow_platform -- fully wired version.

Run as a MODULE from the project root (not as a bare script), so the
`src.*` imports resolve correctly:

    python -m control_panel.panel_server

Responsibilities:
  1. Start/stop src/sensors/mock_sensors.py as a real subprocess.
  2. Bridge: pull live IMU samples from LSL -> compute joint angles
     (src/kinematics/arm_kinematics.py) -> compute elbow torque against
     the real AK45-36 limits (src/dynamics/arm_inverse_dynamics.py) ->
     broadcast both to every connected panel.html client.
  3. Answer simple request/response commands (get_exo_specs, list_sessions).

The LSL pull + MuJoCo inverse-dynamics work is blocking, so it runs in a
background thread, not in the asyncio event loop -- results are handed
back to the event loop via asyncio.run_coroutine_threadsafe().
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import websockets
from pylsl import StreamInlet, StreamInfo, StreamOutlet, resolve_byprop
from scipy.spatial.transform import Rotation as R

from src.exo.exo_specs import EXO


def compute_assist_split(total_torque_nm: float, assist_pct: float) -> dict:
    """Splits the total required elbow torque into an exo share and a
    human (muscle) share, based on the assumed assist percentage. This
    is a simple linear partition (torque is additive along one axis),
    not a re-simulation -- it answers 'if the exo carries X% of the
    load, how much does the human still need to supply', using the
    mj_inverse() total that's already computed."""
    exo_share_nm = total_torque_nm * (assist_pct / 100.0)
    human_share_nm = total_torque_nm - exo_share_nm
    return {
        "exo_share_nm": exo_share_nm,
        "exo_share_classification": EXO.classify_torque(exo_share_nm),
        "human_share_nm": human_share_nm,
        "assist_pct": assist_pct,
    }
from src.kinematics.arm_kinematics import compute_joint_angles
from src.dynamics.arm_inverse_dynamics import ArmInverseDynamics
from src.dynamics.arm_inverse_dynamics_shoulder import ShoulderElbowInverseDynamics

CONNECTED = set()
MAIN_LOOP = None
CURRENT_MODE = "elbow"  # "elbow" (fixed shoulder, Stage 3 validated) or "shoulder" (r_shoulder_elev active)
CURRENT_LOAD_KG = 0.0    # hand-held load, only meaningful/applied in "shoulder" mode
CURRENT_ASSIST_PCT = 0.0  # 0-100: what fraction of required elbow torque the exo is assumed to supply
LIVE_STATE_FILE = "data/live_state.json"  # cross-process state read by the (separate) viewer process


def write_live_state():
    os.makedirs("data", exist_ok=True)
    with open(LIVE_STATE_FILE, "w") as f:
        json.dump({"load_kg": CURRENT_LOAD_KG}, f)


# ------------------------------------------------------------- Sessions

SESSIONS_DIR = "data/sessions"
recording_file = None
recording_writer = None
recording_started_at = None


def start_recording():
    global recording_file, recording_writer, recording_started_at
    import csv
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = f"{SESSIONS_DIR}/session_{timestamp}.csv"
    recording_file = open(path, "w", newline="")
    recording_writer = csv.writer(recording_file)
    recording_writer.writerow([
        "t_s", "mode", "shoulder_deg", "elbow_deg",
        "elbow_torque_nm", "elbow_classification", "shoulder_torque_nm",
        "load_kg", "assist_pct", "human_torque_nm", "exo_share_nm",
    ])
    recording_started_at = time.time()
    return path


def stop_recording():
    global recording_file, recording_writer
    if recording_file is not None:
        recording_file.close()
    recording_file = None
    recording_writer = None


def record_sample(kinematics: dict, torque: dict):
    """Called from the bridge loops every time a torque sample is
    broadcast -- writes one CSV row if a recording is active. Cheap
    no-op otherwise (a None check), so it's safe to call unconditionally."""
    if recording_writer is None:
        return
    t = round(time.time() - recording_started_at, 3)
    recording_writer.writerow([
        t, torque.get("mode", ""),
        kinematics.get("shoulder_elevation_deg", ""), kinematics.get("elbow_flexion_deg", ""),
        torque.get("elbow_torque_nm", ""), torque.get("classification", ""),
        torque.get("shoulder_torque_nm", ""),
        torque.get("load_kg", ""), torque.get("assist_pct", ""),
        torque.get("human_share_nm", ""), torque.get("exo_share_nm", ""),
    ])
    recording_file.flush()  # small sessions, safety over throughput -- always flush


def list_sessions():
    if not os.path.exists(SESSIONS_DIR):
        return []
    files = sorted(os.listdir(SESSIONS_DIR), reverse=True)
    return [f for f in files if f.endswith(".csv")]

mock_process = None
bridge_thread = None
bridge_stop_event = threading.Event()


# ---------------------------------------------------------------- WebSocket

async def handler(websocket):
    CONNECTED.add(websocket)
    try:
        async for message in websocket:
            cmd = json.loads(message)
            await handle_command(websocket, cmd)
    finally:
        CONNECTED.discard(websocket)


async def handle_command(websocket, cmd: dict):
    action = cmd.get("action")

    if action == "get_exo_specs":
        await websocket.send(json.dumps({
            "type": "exo_specs",
            "continuous_nm": EXO.torque_continuous_nm,
            "peak_nm": EXO.torque_peak_nm,
            "rom_deg": [EXO.rom_min_deg, EXO.rom_max_deg],
        }))

    elif action == "start_mock_sensors":
        mode = cmd.get("mode", "elbow")
        ok = start_sensors_and_bridge(mode)
        await broadcast({"type": "status", "sensors": "running" if ok else "already running", "mode": mode})

    elif action == "stop_mock_sensors":
        stop_sensors_and_bridge()
        await broadcast({"type": "status", "sensors": "stopped"})

    elif action == "list_sessions":
        await websocket.send(json.dumps({"type": "sessions", "items": list_sessions()}))

    elif action == "start_recording":
        path = start_recording()
        await broadcast({"type": "status", "recording": "started", "path": path})

    elif action == "stop_recording":
        stop_recording()
        await broadcast({"type": "status", "recording": "stopped"})
        await websocket.send(json.dumps({"type": "sessions", "items": list_sessions()}))

    elif action == "download_session":
        filename = cmd.get("filename", "")
        filepath = os.path.join(SESSIONS_DIR, filename)
        if os.path.exists(filepath) and filename.endswith(".csv"):
            with open(filepath, "r") as f:
                content = f.read()
            await websocket.send(json.dumps({
                "type": "session_csv", "filename": filename, "content": content,
            }))

    elif action == "launch_viewer":
        launch_3d_viewer()
        await broadcast({"type": "status", "viewer": "launched"})

    elif action == "set_load":
        global CURRENT_LOAD_KG
        CURRENT_LOAD_KG = float(cmd.get("kg", 0.0))
        write_live_state()
        await broadcast({"type": "status", "load_kg": CURRENT_LOAD_KG})

    elif action == "set_assist_pct":
        global CURRENT_ASSIST_PCT
        CURRENT_ASSIST_PCT = max(0.0, min(100.0, float(cmd.get("pct", 0.0))))
        await broadcast({"type": "status", "assist_pct": CURRENT_ASSIST_PCT})

    elif action == "set_manual_pose":
        mode = cmd.get("mode", "elbow")
        shoulder_deg = float(cmd.get("shoulder_deg", 0.0))
        elbow_deg = float(cmd.get("elbow_deg", 0.0))
        start_manual_pose(mode, shoulder_deg, elbow_deg)
        await broadcast({"type": "status", "sensors": "manual pose", "mode": mode})

    elif action == "generate_heatmap":
        await websocket.send(json.dumps({"type": "viz_status", "which": "heatmap", "state": "running"}))
        asyncio.create_task(run_viz_script(
            websocket, ["-m", "src.dynamics.visualize_shoulder_boundary"],
            "data/shoulder_elbow_torque_heatmap.png", "heatmap"))

    elif action == "capture_poses":
        view = cmd.get("view", "front")
        camera_args = {
            "front": ["--azimuth", "90", "--elevation", "0"],
            "side": ["--azimuth", "0", "--elevation", "0"],
            "top": ["--azimuth", "90", "--elevation", "-80"],
        }.get(view, ["--azimuth", "90", "--elevation", "0"])
        await websocket.send(json.dumps({"type": "viz_status", "which": "poses", "state": "running"}))
        asyncio.create_task(run_viz_script(
            websocket, ["-m", "src.dynamics.capture_reference_poses", "--mode", CURRENT_MODE] + camera_args,
            "data/reference_poses/grid.png", "poses"))

    else:
        await websocket.send(json.dumps({"type": "error", "message": f"unknown action: {action}"}))


async def broadcast(payload: dict):
    if not CONNECTED:
        return
    msg = json.dumps(payload)
    await asyncio.gather(*(ws.send(msg) for ws in CONNECTED), return_exceptions=True)


async def run_viz_script(websocket, script_args: list, output_png: str, which: str):
    """Runs a visualization script (heatmap or reference-pose capture) as
    a subprocess, waits for it to finish (can take a while -- the
    reference-pose script especially, since it renders offscreen), then
    reads the resulting PNG and sends it back as a base64 data URL so the
    browser can display it directly with no separate file server needed."""
    loop = asyncio.get_running_loop()

    def run_blocking():
        result = subprocess.run([sys.executable] + script_args, capture_output=True, text=True)
        return result

    result = await loop.run_in_executor(None, run_blocking)

    if result.returncode != 0:
        print(f"[viz:{which}] failed:\n{result.stderr}")
        await websocket.send(json.dumps({
            "type": "viz_status", "which": which, "state": "error",
            "message": result.stderr[-500:] if result.stderr else "unknown error",
        }))
        return

    if not os.path.exists(output_png):
        await websocket.send(json.dumps({
            "type": "viz_status", "which": which, "state": "error",
            "message": f"script finished but {output_png} was not found",
        }))
        return

    with open(output_png, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    await websocket.send(json.dumps({
        "type": "viz_image", "which": which, "image_base64": b64,
    }))
    await websocket.send(json.dumps({"type": "viz_status", "which": which, "state": "done"}))


def broadcast_threadsafe(payload: dict):
    """Call from the background bridge thread (not the event loop)."""
    if MAIN_LOOP is None:
        return
    asyncio.run_coroutine_threadsafe(broadcast(payload), MAIN_LOOP)


# ------------------------------------------------------- Sensor subprocess

def start_sensors_and_bridge(mode: str = "elbow"):
    global mock_process, bridge_thread, CURRENT_MODE
    stop_sensors_and_bridge()  # always clean up whatever was running (live sensors OR manual pose) first

    CURRENT_MODE = mode
    mock_process = subprocess.Popen([sys.executable, "src/sensors/mock_sensors.py", "--mode", mode])
    bridge_stop_event.clear()
    bridge_thread = threading.Thread(target=lsl_bridge_loop, args=(mode,), daemon=True)
    bridge_thread.start()
    return True


def stop_sensors_and_bridge():
    global mock_process, bridge_thread
    bridge_stop_event.set()
    # Wait for the previous thread to actually exit before returning --
    # without this, a fast stop-then-start (or switching between live
    # sensors and manual pose) could leave two threads publishing to the
    # same LSL stream names at once, causing exactly the "have to click
    # Stop first" symptom this was fixed for.
    if bridge_thread is not None and bridge_thread.is_alive():
        bridge_thread.join(timeout=2.0)
    if mock_process is not None:
        mock_process.terminate()
        try:
            mock_process.wait(timeout=2.0)
        except Exception:
            pass
        mock_process = None


# ------------------------------------------------------------- Manual pose

def start_manual_pose(mode: str, shoulder_deg: float, elbow_deg: float):
    """Sets a fixed pose instead of driving from live sensors -- useful
    to visually sanity-check whether a given angle actually looks like
    what you expect before trusting it in a live sweep. Publishes the
    SAME LSL stream names mock_sensors.py uses, so the 3D viewer (a
    separate process, subscribing generically to those names) shows this
    pose automatically without needing to know anything special --
    reuses the existing LSL architecture instead of inventing a new
    channel for this one feature."""
    global mock_process, bridge_thread, CURRENT_MODE
    stop_sensors_and_bridge()  # now properly waits for the old thread to exit before we start a new one
    CURRENT_MODE = mode
    bridge_stop_event.clear()
    bridge_thread = threading.Thread(
        target=manual_pose_loop, args=(mode, shoulder_deg, elbow_deg), daemon=True)
    bridge_thread.start()


def manual_pose_loop(mode: str, shoulder_deg: float, elbow_deg: float):
    print(f"[manual pose] mode='{mode}' shoulder={shoulder_deg}deg elbow={elbow_deg}deg")

    info_t = StreamInfo("MockXsensTorso", "Orientation", 4, 60, "float32", "torso001")
    info_u = StreamInfo("MockXsensUpperArm", "Orientation", 4, 60, "float32", "upperarm001")
    info_f = StreamInfo("MockXsensForearm", "Orientation", 4, 60, "float32", "forearm001")
    outlet_t, outlet_u, outlet_f = StreamOutlet(info_t), StreamOutlet(info_u), StreamOutlet(info_f)

    import mujoco
    idyn = ShoulderElbowInverseDynamics() if mode == "shoulder" else ArmInverseDynamics()

    q_torso = [0.0, 0.0, 0.0, 1.0]
    q_upper = R.from_euler('Z', shoulder_deg if mode == "shoulder" else 0, degrees=True).as_quat().tolist()
    r_upper = R.from_quat(q_upper)
    q_forearm = (r_upper * R.from_euler('Z', elbow_deg, degrees=True)).as_quat().tolist()

    elbow_rad = float(np.clip(np.radians(elbow_deg), 0.0, 2.26893))

    while not bridge_stop_event.is_set():
        outlet_t.push_sample(q_torso)
        outlet_u.push_sample(q_upper)
        outlet_f.push_sample(q_forearm)

        if mode == "shoulder":
            shoulder_rad = float(np.clip(np.radians(shoulder_deg), -1.5708, 3.14159))
            idyn.set_joint_angle("r_shoulder_elev", shoulder_rad)
            idyn.set_joint_angle("r_elbow_flex", elbow_rad)
            idyn.set_hand_load_kg(CURRENT_LOAD_KG)
            report = idyn.full_torque_report()
            broadcast_threadsafe({
                "type": "kinematics", "mode": "shoulder",
                "shoulder_elevation_deg": shoulder_deg, "elbow_flexion_deg": elbow_deg,
                "shoulder_velocity_deg_s": 0.0, "shoulder_acceleration_deg_s2": 0.0,
                "elbow_velocity_deg_s": 0.0, "elbow_acceleration_deg_s2": 0.0,
            })
            broadcast_threadsafe({
                "type": "torque", "mode": "shoulder",
                "elbow_torque_nm": report["elbow_torque_nm"],
                "classification": report["elbow_classification"],
                "shoulder_torque_nm": report["shoulder_torque_nm"],
                "elbow_flexion_deg": elbow_deg, "shoulder_elevation_deg": shoulder_deg,
                "load_kg": CURRENT_LOAD_KG,
                **compute_assist_split(report["elbow_torque_nm"], CURRENT_ASSIST_PCT),
            })
        else:
            idyn.set_elbow_angle("r", elbow_rad)
            idyn.set_hand_load_kg(CURRENT_LOAD_KG)
            report = idyn.elbow_torque_report("r")
            broadcast_threadsafe({
                "type": "kinematics", "mode": "elbow", "elbow_flexion_deg": elbow_deg,
                "elbow_velocity_deg_s": 0.0, "elbow_acceleration_deg_s2": 0.0,
            })
            broadcast_threadsafe({
                "type": "torque", "mode": "elbow",
                "elbow_torque_nm": report["elbow_torque_nm"],
                "classification": report["classification"], "elbow_flexion_deg": elbow_deg,
                "load_kg": CURRENT_LOAD_KG,
                **compute_assist_split(report["elbow_torque_nm"], CURRENT_ASSIST_PCT),
            })

        time.sleep(1 / 10)  # static pose -- 10 Hz is plenty, just keeps the LSL stream alive

    print("[manual pose] stopped.")


# ---------------------------------------------------------- 3D viewer launch

viewer_process = None


def launch_3d_viewer():
    """Spawns viewer/mujoco_viewer.py as its own desktop window (native
    MuJoCo/OpenGL, can't be embedded in the browser panel -- this just
    saves opening a separate terminal for it). Run as a module (-m) so
    its own `src.*` imports resolve the same way panel_server.py's do.
    Passes the currently active mode so the viewer loads the matching
    model (elbow-only vs shoulder+elbow).

    ALWAYS closes any previously-launched viewer first and starts a
    fresh one -- the viewer fixes its mode at startup (it's a separate
    process, has no way to notice a later mode change), so switching
    modes without this would leave a stale viewer open showing the old
    model while silently doing nothing on the next "Launch" click."""
    global viewer_process
    if viewer_process is not None and viewer_process.poll() is None:
        viewer_process.terminate()
        try:
            viewer_process.wait(timeout=2.0)
        except Exception:
            pass
    viewer_process = subprocess.Popen(
        [sys.executable, "-m", "viewer.mujoco_viewer", "--mode", CURRENT_MODE])
    return True


# ------------------------------------------------------------ LSL -> panel

def lsl_bridge_loop(mode: str = "elbow"):
    """Runs in a background thread. Waits for the mock IMU streams to come
    up, then continuously computes kinematics + torque and pushes both to
    the panel over WebSocket. Behavior depends on mode:
      - "elbow": fixed-shoulder model (right_arm_with_exo.xml), matching
        the already-validated Stage 3 pipeline exactly.
      - "shoulder": shoulder+elbow model (right_arm_shoulder_elbow_with_exo.xml),
        reports BOTH joints' torque -- only elbow is classified against
        the AK45-36 (this project's exo is elbow-only)."""
    print(f"[bridge] mode='{mode}'. waiting for LSL streams (MockXsensTorso/UpperArm/Forearm)...")

    def wait_for_inlet(name, timeout=15):
        streams = resolve_byprop("name", name, timeout=timeout)
        if not streams:
            print(f"[bridge] stream '{name}' not found after {timeout}s -- giving up.")
            return None
        return StreamInlet(streams[0])

    inlet_torso = wait_for_inlet("MockXsensTorso")
    inlet_upper = wait_for_inlet("MockXsensUpperArm")
    inlet_fore = wait_for_inlet("MockXsensForearm")
    if not all([inlet_torso, inlet_upper, inlet_fore]):
        print("[bridge] one or more IMU streams unavailable -- bridge exiting.")
        return

    print("[bridge] all 3 IMU streams connected. Starting live kinematics/torque bridge.")
    import mujoco  # local import: only needed in this thread

    if mode == "shoulder":
        idyn = ShoulderElbowInverseDynamics()
    else:
        idyn = ArmInverseDynamics()

    # Finite-difference state for velocity/acceleration -- simple
    # backward-difference, fine at the panel's own ~30 Hz update rate.
    diff_state = {"t": None, "elbow_deg": None, "elbow_vel": 0.0,
                  "shoulder_deg": None, "shoulder_vel": 0.0}

    def update_derivatives(elbow_deg, shoulder_deg=None):
        now = time.time()
        elbow_vel = elbow_acc = 0.0
        shoulder_vel = shoulder_acc = 0.0
        if diff_state["t"] is not None:
            dt = max(now - diff_state["t"], 1e-3)
            elbow_vel = (elbow_deg - diff_state["elbow_deg"]) / dt
            elbow_acc = (elbow_vel - diff_state["elbow_vel"]) / dt
            if shoulder_deg is not None and diff_state["shoulder_deg"] is not None:
                shoulder_vel = (shoulder_deg - diff_state["shoulder_deg"]) / dt
                shoulder_acc = (shoulder_vel - diff_state["shoulder_vel"]) / dt
        diff_state["t"] = now
        diff_state["elbow_deg"] = elbow_deg
        diff_state["elbow_vel"] = elbow_vel
        if shoulder_deg is not None:
            diff_state["shoulder_deg"] = shoulder_deg
            diff_state["shoulder_vel"] = shoulder_vel
        return elbow_vel, elbow_acc, shoulder_vel, shoulder_acc

    while not bridge_stop_event.is_set():
        q_torso, _ = inlet_torso.pull_sample(timeout=0.5)
        q_upper, _ = inlet_upper.pull_sample(timeout=0.5)
        q_fore, _ = inlet_fore.pull_sample(timeout=0.5)
        if q_torso is None or q_upper is None or q_fore is None:
            continue  # no new sample yet, try again

        angles = compute_joint_angles(np.array(q_torso), np.array(q_upper), np.array(q_fore))
        elbow_rad = float(np.clip(np.radians(angles["elbow_flexion_deg"]), 0.0, 2.26893))

        if mode == "shoulder":
            shoulder_rad = float(np.clip(np.radians(angles["shoulder_elevation_deg"]), -1.5708, 3.14159))
            elbow_vel, elbow_acc, shoulder_vel, shoulder_acc = update_derivatives(
                angles["elbow_flexion_deg"], angles["shoulder_elevation_deg"])
            kin_payload = {
                "type": "kinematics",
                "mode": "shoulder",
                "shoulder_elevation_deg": angles["shoulder_elevation_deg"],
                "elbow_flexion_deg": angles["elbow_flexion_deg"],
                "elbow_velocity_deg_s": elbow_vel, "elbow_acceleration_deg_s2": elbow_acc,
                "shoulder_velocity_deg_s": shoulder_vel, "shoulder_acceleration_deg_s2": shoulder_acc,
            }
            broadcast_threadsafe(kin_payload)
            idyn.set_joint_angle("r_shoulder_elev", shoulder_rad)
            idyn.set_joint_angle("r_elbow_flex", elbow_rad)
            idyn.set_hand_load_kg(CURRENT_LOAD_KG)  # applies at the wrist, internally calls mj_forward
            report = idyn.full_torque_report()
            torque_payload = {
                "type": "torque",
                "mode": "shoulder",
                "elbow_torque_nm": report["elbow_torque_nm"],
                "classification": report["elbow_classification"],
                "shoulder_torque_nm": report["shoulder_torque_nm"],
                "elbow_flexion_deg": angles["elbow_flexion_deg"],
                "shoulder_elevation_deg": angles["shoulder_elevation_deg"],
                "load_kg": CURRENT_LOAD_KG,
                **compute_assist_split(report["elbow_torque_nm"], CURRENT_ASSIST_PCT),
            }
            broadcast_threadsafe(torque_payload)
            record_sample(kin_payload, torque_payload)
        else:
            elbow_vel, elbow_acc, _, _ = update_derivatives(angles["elbow_flexion_deg"])
            kin_payload = {
                "type": "kinematics",
                "mode": "elbow",
                "shoulder_euler_deg": angles["shoulder_euler_deg"],
                "elbow_flexion_deg": angles["elbow_flexion_deg"],
                "elbow_velocity_deg_s": elbow_vel, "elbow_acceleration_deg_s2": elbow_acc,
            }
            broadcast_threadsafe(kin_payload)
            idyn.set_elbow_angle("r", elbow_rad)
            idyn.set_hand_load_kg(CURRENT_LOAD_KG)
            report = idyn.elbow_torque_report("r")
            torque_payload = {
                "type": "torque",
                "mode": "elbow",
                "elbow_torque_nm": report["elbow_torque_nm"],
                "classification": report["classification"],
                "elbow_flexion_deg": angles["elbow_flexion_deg"],
                "load_kg": CURRENT_LOAD_KG,
                **compute_assist_split(report["elbow_torque_nm"], CURRENT_ASSIST_PCT),
            }
            broadcast_threadsafe(torque_payload)
            record_sample(kin_payload, torque_payload)

        time.sleep(1 / 30)  # ~30 Hz panel update rate -- plenty for a dashboard

    print("[bridge] stopped.")


# --------------------------------------------------------------------- main

async def main():
    global MAIN_LOOP
    MAIN_LOOP = asyncio.get_running_loop()
    async with websockets.serve(handler, "localhost", 8765):
        print("Control panel server running at ws://localhost:8765")
        print("Open control_panel/panel.html in a browser, then click 'Start mock sensors'.")
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    asyncio.run(main())
