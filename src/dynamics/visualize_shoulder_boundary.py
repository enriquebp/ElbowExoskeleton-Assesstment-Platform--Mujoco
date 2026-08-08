"""
Generates a 2D heatmap of required elbow torque across the shoulder x
elbow posture grid, with the AK45-36's real 15 Nm continuous / 24 Nm
peak limits drawn as contour lines -- a visual version of the table in
src/dynamics/investigate_shoulder_boundary.py, easier to read at a
glance for a report or presentation.

Usage:
    python -m src.dynamics.visualize_shoulder_boundary

Requires matplotlib (pip install matplotlib --break-system-packages if
not already present in the exo_elbow_platform env).
"""

import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")  # no GUI needed, just save a PNG
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.dynamics.arm_inverse_dynamics_shoulder import ShoulderElbowInverseDynamics
from src.exo.exo_specs import EXO

OUTPUT_PATH = "data/shoulder_elbow_torque_heatmap.png"
STEP_DEG = 5  # finer than the 10-deg table -- smoother contour lines


def main():
    idyn = ShoulderElbowInverseDynamics()

    shoulders = list(range(0, 91, STEP_DEG))
    elbows = list(range(0, 121, STEP_DEG))
    grid = np.zeros((len(shoulders), len(elbows)))

    print(f"Sweeping {len(shoulders)} x {len(elbows)} = {len(shoulders)*len(elbows)} combinations...")
    for i, shoulder_deg in enumerate(shoulders):
        for j, elbow_deg in enumerate(elbows):
            idyn.set_joint_angle("r_shoulder_elev", np.radians(shoulder_deg))
            idyn.set_joint_angle("r_elbow_flex", np.radians(elbow_deg))
            mujoco.mj_forward(idyn.model, idyn.data)
            report = idyn.full_torque_report()
            grid[i, j] = abs(report["elbow_torque_nm"])

    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = LinearSegmentedColormap.from_list(
        "torque", ["#2E5E4E", "#2E5E4E", "#d98c00", "#b33"], N=256)
    vmax = EXO.torque_peak_nm
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                    extent=[min(elbows), max(elbows), min(shoulders), max(shoulders)])

    levels = [EXO.torque_continuous_nm, EXO.torque_peak_nm]
    CS = ax.contour(elbows, shoulders, grid, levels=levels, colors=["white", "black"], linewidths=2)
    ax.clabel(CS, inline=True,
              fmt={EXO.torque_continuous_nm: f"{EXO.torque_continuous_nm} Nm (continuous)",
                   EXO.torque_peak_nm: f"{EXO.torque_peak_nm} Nm (peak)"},
              fontsize=9)

    ax.set_xlabel("Elbow flexion (deg)", fontsize=12)
    ax.set_ylabel("Shoulder elevation (deg)", fontsize=12)
    ax.set_title("Required elbow torque (|Nm|) vs. shoulder + elbow posture\n"
                 "(static, arm's own weight only)", fontsize=12)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Elbow torque magnitude (Nm)")

    plt.tight_layout()
    import os
    os.makedirs("data", exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
