

https://github.com/user-attachments/assets/76508135-511e-4564-b9c9-0aaba968e855





# exo_elbow_platform

**Repo:** [github.com/enriquebp/exo-elbow-platform](https://github.com/enriquebp/exo-elbow-platform)

A real-time digital-twin platform for evaluating a real elbow exoskeleton (Cubemars AK45-36 actuator, on the [Penn Figueroa Lab open-source elbow exoskeleton](https://github.com/penn-figueroa-lab/elbow_exoskeleton)) against real human biomechanics — before any hardware is built or modified.

**Core question:** can the real actuator (15 Nm continuous / 24 Nm peak) supply the torque a human elbow (and shoulder) actually need, across realistic postures and hand-held loads?

Built on [MyoSuite](https://github.com/MyoHub/myosuite) (muscle-driven biomechanics) and [MuJoCo](https://mujoco.org/) (physics), with a live browser control panel, a synchronized 3D viewer, and an interactive exo-CAD calibration tool.

---

## Table of contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [What's implemented](#whats-implemented)
- [Key findings so far](#key-findings-so-far)
- [Known limitations](#known-limitations)
- [Documentation](#documentation)
- [License & attribution](#license--attribution)

## Requirements

| | |
|---|---|
| OS | Windows (developed/tested), should work on Linux/macOS with minor path adjustments |
| Python | 3.10 |
| Package manager | Miniconda / Anaconda |
| GPU | Not required — MuJoCo runs on CPU here |
| Disk | ~2 GB (MyoSuite + MuJoCo + deps); CAD STL files are a few MB extra, fetched separately |

Core dependencies (see [`environment.yml`](environment.yml) / [`requirements.txt`](requirements.txt) for exact versions): `mujoco`, `myosuite`, `pylsl`, `websockets`, `numpy`, `scipy`, `matplotlib`, `trimesh`, `pytest`.

## Installation

```bash
# 1. Clone
git clone https://github.com/enriquebp/exo-elbow-platform.git exo_elbow_platform
cd exo_elbow_platform

# 2. Create and activate the environment
conda env create -f environment.yml
conda activate exo_elbow_platform

# 3. Fetch the real exo CAD files (not bundled here -- see "Exo CAD files" below)
#    Download the .STL files from:
#    https://github.com/penn-figueroa-lab/elbow_exoskeleton/tree/main/CAD/STL%20files
#    and place them in models/exo_cad/stl/ (filenames matter -- see that
#    folder's contents for the exact names this project expects).

# 4. Patch the model files' paths for YOUR machine (MuJoCo needs absolute
#    paths for includes/meshes -- this one-time step repoints them)
python setup_paths.py

# 5. Sanity check
python -c "import mujoco; m = mujoco.MjModel.from_xml_path('models/exo_cad/mjcf/right_arm_with_exo.xml'); print('bodies:', m.nbody, 'OK')"
```

### Exo CAD files

The real Penn Figueroa Lab CAD (`.STL` files) are **not bundled in this repo** — their license wasn't independently verified for redistribution, so the safe default is to have you fetch them directly from [the source repo](https://github.com/penn-figueroa-lab/elbow_exoskeleton). This project uses:

- `Upper_arm_linkage_-_Right.STL`
- `Forearm_linkage_assembly.STL`

One file needed a one-time fix before use — `Forearm_linkage_assembly.STL`'s raw vertices were still positioned at their original SolidWorks assembly coordinates rather than recentered to the part's own origin (see [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) for how this was diagnosed). A recentering step is included in the calibration workflow — see that doc if you fetch a different STL revision and hit the same symptom (a piece rendering hundreds of mm away from where it should be).

### Calibration state is checked in

`src/calibration/calibration_state.json` (the exo overlay's calibrated position/rotation) **is committed**, not gitignored — recreating it from scratch means running the interactive calibration tool with live visual feedback, which took real iteration to get right the first time (see `docs/ENGINEERING_NOTES.md`). If you fetch different-revision STL files or need to recalibrate, see [Calibrating the exo overlay](#calibrating-the-exo-overlay) below.

## Quick start

```bash
# Terminal 1: the control panel (also launches sensors/viewer from the browser)
python -m control_panel.panel_server
```

Open `control_panel/panel.html` in a browser, then:

1. Pick a mode (**Elbow only** or **Elbow + Shoulder**) in the Sensors tab, click **Start mock sensors**.
2. Click **Launch 3D Viewer** — a MuJoCo window opens, synced to the same live data as the panel.
3. Watch live torque vs. the real AK45-36 limits in the Torque/Exo tab, adjust hand-held load and exo-assist percentage with the sliders.
4. **Visualizations** tab: generate the shoulder/elbow torque-boundary heatmap or reference-pose snapshots with one click.
5. **Sessions** tab: record a run to CSV for offline analysis.

### Running things individually

```bash
python -m pytest tests/ -v                               # kinematics unit tests
python -m src.dynamics.arm_inverse_dynamics                # static elbow-only torque sweep
python -m src.dynamics.arm_inverse_dynamics_shoulder        # static shoulder+elbow torque sweep
python -m src.dynamics.investigate_shoulder_boundary        # fine torque-boundary table
python -m src.dynamics.investigate_load_capacity            # per-posture max hand-held load
python -m src.dynamics.visualize_shoulder_boundary           # generates the heatmap PNG directly
python -m src.dynamics.capture_reference_poses --mode shoulder  # reference pose snapshots
python -m viewer.mujoco_viewer --mode shoulder               # 3D viewer standalone
python src/sensors/mock_sensors.py --mode shoulder            # mock sensors standalone
```

### Calibrating the exo overlay

```bash
python -m src.calibration.calibrate_exo_alignment --body both
```

Interactive, keyboard-driven (arrows/Page Up-Down to translate, Q/E, `,`/`.`, Z/C to rotate, T/F/S/B for camera views, `P` to save). Progress autosaves to `calibration_state.json` after every keypress — safe to close and resume anytime.

## Project structure

```
exo_elbow_platform/
├── setup_paths.py              # run once after cloning (see Installation)
├── environment.yml / requirements.txt
├── models/exo_cad/
│   ├── mjcf/                   # MuJoCo model XML files (elbow-only, shoulder+elbow)
│   └── stl/                    # exo CAD meshes (fetch yourself -- see above)
├── src/
│   ├── exo/                    # exo_specs.py (real AK45-36 limits), exo_overlay.py (rendering)
│   ├── kinematics/              # IMU quaternions -> joint angles (real-axis projection)
│   ├── dynamics/                # inverse dynamics, torque boundary/load investigations, viz
│   ├── calibration/              # interactive exo CAD alignment tool + saved state
│   └── sensors/                  # mock IMU/EMG streams (LSL)
├── viewer/                     # 3D viewer, synced to the same live data as the panel
├── control_panel/               # WebSocket server + browser UI
├── data/                       # generated outputs (sessions, heatmaps) -- gitignored
├── tests/                      # pytest unit tests
└── docs/
    └── ENGINEERING_NOTES.md    # real bugs found + fixed, in detail
```

## What's implemented

- **Real biomechanics**: MyoSuite's `myoelbow_1dof6muscles_1dofexo` model, 6 real muscles, OpenSim-derived segment mass/inertia (not geom-estimated), real anatomical joint axes.
- **Two analysis modes**: fixed-shoulder (isolated elbow flexion, the originally-validated pipeline) and shoulder+elbow (re-enabled from MyoSuite's own disabled joint definition), selectable live in the panel.
- **Real actuator limits**: the model's idealized exo motor was replaced with one matching the AK45-36's real 15 Nm continuous / 24 Nm peak ratings.
- **Hand-held load**: 0–10 kg, applied at the wrist with the correct moment arm (not the elbow), live-adjustable.
- **Exo assist percentage**: split the required torque between the exoskeleton and the human muscles, live, to see how much the exo actually takes off the person.
- **Live control panel**: dual torque trace (elbow + shoulder), auto-scaling axes, kinematics (angle/velocity/acceleration) table, manual-pose mode for ROM sanity checks, one-click heatmap/pose-snapshot generation, session recording to CSV.
- **3D viewer**: stays in sync with the panel via the same LSL streams; renders the real, interactively-calibrated exo CAD; shows a load-indicator sphere sized to the current hand-held load.
- **Offline analysis**: torque-boundary sweep (which shoulder/elbow postures exceed the actuator's limits) and per-posture load-capacity sweep (how much can each posture actually carry, sustained vs. momentary).

## Key findings so far

- Isolated elbow flexion (fixed shoulder, own weight only): **1.6–6 Nm** required — comfortably within the actuator's continuous rating.
- With the shoulder added, **no posture in the tested range exceeds the 24 Nm peak** — but the **15 Nm continuous** rating is exceeded above roughly 50° shoulder elevation combined with substantial elbow flexion (exact threshold depends on the combination — see `investigate_shoulder_boundary.py`).
- Hand-held load capacity varies sharply by posture (from ≥10 kg near neutral to 0 kg sustained for some elevated/flexed combinations) — and a non-obvious effect was found where added load can *reduce* net torque for certain postures already near the limit unloaded, rather than always making things worse.

Full detail and methodology are in the two-language project documentation in [`docs/reports/`](docs/reports/) — the master document covers the whole project end to end, the companion document focuses specifically on the shoulder+elbow stage.

## Known limitations

- **Right arm only** — bilateral support was deferred once single-arm calibration proved to be a substantial effort on its own (see `docs/ENGINEERING_NOTES.md`).
- **Static analysis only** — torque calculations use `mj_inverse()` at rest (`qvel=qacc=0`); no dynamic/acceleration terms yet.
- **No concrete task defined yet** — the shoulder/elbow/load sweeps are systematic grids, not a specific lifting trajectory (floor-to-shelf, etc.) — that's the next major step.
- **Mass/inertia not independently cross-checked against OpenSim** — currently trusting MyoSuite's own explicit `<inertial>` values.
- A MuJoCo mesh-compilation quirk (compiled `geom_pos`/`geom_quat` not matching the XML source for the exo CAD meshes) is **worked around**, not fully explained — see `docs/ENGINEERING_NOTES.md`.

## Documentation

- [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) — real bugs found and fixed, in technical detail (STL recentering, the MuJoCo mesh quirk, a kinematics axis bug caught by pytest, race conditions, a viewer/panel timeout mismatch).
- [`docs/reports/`](docs/reports/) — bilingual (English/Spanish) project documentation: the whole-project master document, the shoulder+elbow companion document, and a presentation deck summarizing the project.

## License & attribution

This project's own code is licensed under the [MIT License](LICENSE).

It builds on and includes content from:
- **[MyoSuite](https://github.com/MyoHub/myosuite)** (Vikash Kumar, Vittorio Caggiano, Huawei Wang et al.) — Apache 2.0 license. The `myoelbow_1dof6muscles_1dofexo` musculoskeletal model is used and extended here (shoulder joint re-enabled, exo actuator limits changed) under that license.
- **[Penn Figueroa Robotics Lab elbow_exoskeleton](https://github.com/penn-figueroa-lab/elbow_exoskeleton)** — real hardware specifications (Cubemars AK45-36 actuator ratings, range of motion) and CAD geometry (fetched separately, not bundled — see [Exo CAD files](#exo-cad-files)). Check that repo for its own license before redistributing its CAD content.

Developed at Fraunhofer IPA & IFF.
