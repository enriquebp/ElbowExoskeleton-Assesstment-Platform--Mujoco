"""
Inspects the mass/inertia values actually used by the loaded MyoSuite
myoArm model, to compare against the generic anthropometric estimates
currently in models/exo_cad/mjcf/right_arm_with_exo.xml.

Ported from full_arm_platform's inspect_myoarm_bodies.py. Run this once
the MyoSuite <include> is wired into myoarm_with_exo.xml, before trusting
any torque numbers for publication (see the master document, section
10.2 -- limitations to document honestly).
"""

import mujoco

MODEL_PATH = "models/exo_cad/mjcf/right_arm_with_exo.xml"


def inspect(model_path: str = MODEL_PATH):
    model = mujoco.MjModel.from_xml_path(model_path)
    print(f"{'body':<20} {'mass (kg)':>12} {'inertia diag (kg*m^2)':>30}")
    for i in range(model.nbody):
        name = model.body(i).name or f"body_{i}"
        mass = model.body_mass[i]
        inertia = model.body_inertia[i]
        print(f"{name:<20} {mass:>12.4f} {str(inertia.round(5)):>30}")


if __name__ == "__main__":
    inspect()
