"""
Finer investigation: exactly where does elbow torque cross from within
the AK45-36's 15 Nm continuous limit into peak-only territory, as a
function of shoulder angle? The coarse 30-deg-step sweep in
demo_sweep() found two combinations over the line (60/120 and 90/60,
90/120) -- this narrows down the actual boundary.

Usage:
    python -m src.dynamics.investigate_shoulder_boundary
"""

import numpy as np
import mujoco

from src.dynamics.arm_inverse_dynamics_shoulder import ShoulderElbowInverseDynamics
from src.exo.exo_specs import EXO


def main():
    idyn = ShoulderElbowInverseDynamics()
    print(f"Continuous limit: {EXO.torque_continuous_nm} Nm | Peak limit: {EXO.torque_peak_nm} Nm\n")

    # Fine grid: shoulder 0-90 in steps of 10, elbow 0-120 in steps of 10
    print(f"{'shoulder':>9} {'elbow':>7} {'elbow_Nm':>10} {'class':>10}")
    first_exceed = None
    for shoulder_deg in range(0, 91, 10):
        for elbow_deg in range(0, 121, 10):
            idyn.set_joint_angle("r_shoulder_elev", np.radians(shoulder_deg))
            idyn.set_joint_angle("r_elbow_flex", np.radians(elbow_deg))
            mujoco.mj_forward(idyn.model, idyn.data)
            report = idyn.full_torque_report()
            nm = report["elbow_torque_nm"]
            cls = report["elbow_classification"]
            marker = ""
            if cls != "ok" and first_exceed is None:
                first_exceed = (shoulder_deg, elbow_deg, nm)
                marker = "  <-- first combination over the continuous limit"
            print(f"{shoulder_deg:>9} {elbow_deg:>7} {nm:>10.3f} {cls:>10}{marker}")

    if first_exceed:
        s, e, nm = first_exceed
        print(f"\nFirst combination exceeding the 15 Nm continuous limit: "
              f"shoulder={s} deg, elbow={e} deg ({nm:.2f} Nm)")
    else:
        print("\nNo combination in this grid exceeded the continuous limit.")


if __name__ == "__main__":
    main()
