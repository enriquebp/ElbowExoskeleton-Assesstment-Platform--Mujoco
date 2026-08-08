"""
For each shoulder/elbow posture already characterized (own-weight-only,
see investigate_shoulder_boundary.py), sweeps a hand-held load from 0 to
10 kg (in 1 kg steps) and reports the SMALLEST load that pushes required
elbow torque past the AK45-36's continuous (15 Nm) and peak (24 Nm)
limits -- i.e. "how much can this posture actually carry", not just
"can it carry a fixed 10 kg".

Load is applied as a downward force at the wrist site (not the elbow),
so the moment arm is physically correct for something actually held in
the hand -- see ShoulderElbowInverseDynamics.set_hand_load_kg().

Usage:
    python -m src.dynamics.investigate_load_capacity
"""

import numpy as np
import mujoco

from src.dynamics.arm_inverse_dynamics_shoulder import ShoulderElbowInverseDynamics
from src.exo.exo_specs import EXO

SHOULDER_STEPS = range(0, 91, 15)
ELBOW_STEPS = range(0, 121, 20)
LOAD_STEPS_KG = list(range(0, 11, 1))  # 0..10 kg, 1 kg resolution


def find_capacity(idyn, shoulder_deg, elbow_deg):
    """Returns (max_kg_within_continuous, max_kg_within_peak). Either can
    be None if even 0 kg already exceeds (posture unusable even unloaded)
    or if 10 kg is never exceeded (posture handles the full test range)."""
    idyn.set_joint_angle("r_shoulder_elev", np.radians(shoulder_deg))
    idyn.set_joint_angle("r_elbow_flex", np.radians(elbow_deg))

    max_continuous = None
    max_peak = None
    exceeded_continuous = False
    exceeded_peak = False

    for kg in LOAD_STEPS_KG:
        idyn.set_hand_load_kg(kg)
        report = idyn.full_torque_report()
        nm = abs(report["elbow_torque_nm"])

        if nm <= EXO.torque_continuous_nm and not exceeded_continuous:
            max_continuous = kg
        else:
            exceeded_continuous = True

        if nm <= EXO.torque_peak_nm and not exceeded_peak:
            max_peak = kg
        else:
            exceeded_peak = True

    idyn.set_hand_load_kg(0)  # reset for the next posture
    return max_continuous, max_peak


def main():
    idyn = ShoulderElbowInverseDynamics()
    print(f"Continuous limit: {EXO.torque_continuous_nm} Nm | Peak limit: {EXO.torque_peak_nm} Nm")
    print("Load applied at the wrist, 0-10 kg in 1 kg steps.\n")
    print(f"{'shoulder':>9} {'elbow':>7} {'max_kg(continuous)':>19} {'max_kg(peak)':>13}")

    for shoulder_deg in SHOULDER_STEPS:
        for elbow_deg in ELBOW_STEPS:
            max_c, max_p = find_capacity(idyn, shoulder_deg, elbow_deg)
            c_label = f"{max_c} kg" if max_c is not None else "0 kg (already over)"
            p_label = f"{max_p} kg" if max_p is not None else "0 kg (already over)"
            if max_c == LOAD_STEPS_KG[-1]:
                c_label = f">={max_c} kg"
            if max_p == LOAD_STEPS_KG[-1]:
                p_label = f">={max_p} kg"
            print(f"{shoulder_deg:>9} {elbow_deg:>7} {c_label:>19} {p_label:>13}")

    print("\n'max_kg(continuous)' = heaviest load this posture can SUSTAIN indefinitely.")
    print("'max_kg(peak)' = heaviest load this posture can handle MOMENTARILY (brief lift/pass-through).")


if __name__ == "__main__":
    main()
