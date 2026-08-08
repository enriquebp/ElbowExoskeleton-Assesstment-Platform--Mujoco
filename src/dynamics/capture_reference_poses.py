"""
Captures reference snapshots of the arm at the key posture limits used
throughout this project's analysis (elbow 0deg/120deg, shoulder
0deg/90deg), so the angle numbers in tables/heatmaps can be matched
against what the arm actually looks like.

Uses MuJoCo's offscreen renderer (mujoco.Renderer) -- no window/display
needed, works over SSH or in a headless environment too.

Usage:
    python -m src.dynamics.capture_reference_poses
    python -m src.dynamics.capture_reference_poses --mode elbow   (fixed-shoulder model instead)

Saves individual PNGs plus one combined grid image to data/reference_poses/.
"""

import argparse
import os
import numpy as np
import mujoco

from src.exo.exo_overlay import load_calibration, build_overlay_pieces, apply_overlay

MODEL_PATHS = {
    "elbow": "models/exo_cad/mjcf/right_arm_with_exo.xml",
    "shoulder": "models/exo_cad/mjcf/right_arm_shoulder_elbow_with_exo.xml",
}
OUTDIR = "data/reference_poses"
WIDTH, HEIGHT = 640, 480


def capture(model, data, overlay_pieces, renderer, camera_azimuth, camera_elevation, camera_distance, camera_lookat):
    cam = mujoco.MjvCamera()
    cam.azimuth = camera_azimuth
    cam.elevation = camera_elevation
    cam.distance = camera_distance
    cam.lookat[:] = camera_lookat

    mujoco.mj_forward(model, data)
    apply_overlay(data, overlay_pieces)
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["elbow", "shoulder"], default="shoulder")
    parser.add_argument("--azimuth", type=float, default=90)
    parser.add_argument("--elevation", type=float, default=-10)
    parser.add_argument("--distance", type=float, default=1.0)
    args = parser.parse_args()

    model_path = MODEL_PATHS[args.mode]
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)

    calibration = load_calibration()
    overlay_pieces = build_overlay_pieces(model, calibration)

    elbow_qadr = model.jnt_qposadr[model.joint("r_elbow_flex").id]
    has_shoulder = args.mode == "shoulder"
    if has_shoulder:
        shoulder_qadr = model.jnt_qposadr[model.joint("r_shoulder_elev").id]

    # Lookat centered roughly on the upper arm/elbow region -- adjust here
    # if the captured images are framed oddly for your camera setup.
    lookat = [-0.1, -0.15, 1.25]

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    os.makedirs(OUTDIR, exist_ok=True)

    if has_shoulder:
        poses = [
            ("shoulder0_elbow0", 0, 0),
            ("shoulder0_elbow120", 0, 120),
            ("shoulder90_elbow0", 90, 0),
            ("shoulder90_elbow120", 90, 120),
        ]
    else:
        poses = [
            ("elbow0", 0, 0),
            ("elbow60", 0, 60),
            ("elbow120", 0, 120),
        ]

    images = {}
    for label, shoulder_deg, elbow_deg in poses:
        if has_shoulder:
            data.qpos[shoulder_qadr] = np.radians(shoulder_deg)
        data.qpos[elbow_qadr] = np.radians(elbow_deg)

        img = capture(model, data, overlay_pieces, renderer,
                       args.azimuth, args.elevation, args.distance, lookat)
        images[label] = img

        try:
            from PIL import Image
            Image.fromarray(img).save(f"{OUTDIR}/{label}.png")
        except ImportError:
            import matplotlib.pyplot as plt
            plt.imsave(f"{OUTDIR}/{label}.png", img)
        print(f"Saved {OUTDIR}/{label}.png  (shoulder={shoulder_deg}deg elbow={elbow_deg}deg)")

    # Combined grid for quick side-by-side comparison
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(poses)
        ncols = 2 if has_shoulder else 3
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = np.array(axes).reshape(-1)
        for ax, (label, shoulder_deg, elbow_deg) in zip(axes, poses):
            ax.imshow(images[label])
            title = f"elbow={elbow_deg}°" if not has_shoulder else f"shoulder={shoulder_deg}°, elbow={elbow_deg}°"
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        for ax in axes[len(poses):]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/grid.png", dpi=130)
        print(f"Saved {OUTDIR}/grid.png (combined view)")
    except ImportError:
        print("matplotlib not available -- skipped combined grid image, individual PNGs still saved.")


if __name__ == "__main__":
    main()
