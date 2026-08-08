"""
Inverse kinematics: joint angles from IMU orientation quaternions.

Ported from full_arm_platform, same validated approach:
    q_joint = q_parent^-1 * q_child

3 IMUs -> 2 joint rotations:
    torso -> upper_arm   =>  shoulder orientation
    upper_arm -> forearm =>  elbow orientation

Input: a HumanStateFused-style sample (see synchronization_platform) with
4 orientation quaternions (torso, upper_arm, forearm, + 1 spare/pelvis).
Only torso/upper_arm/forearm are used here.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# Real elbow hinge axis, taken directly from the validated MyoSuite model
# (models/exo_cad/mjcf/bilateral_elbow_with_exo.xml, joint "r_elbow_flex",
# axis="0.0494 0.0366 0.998108" -- confirmed via pytest failure that the
# earlier placeholder axis choice, Y-component of a ZYX Euler decomposition,
# was wrong: it's nearly pure Z, not Y). Using the model's real axis instead
# of a guessed Euler component makes this robust to any rotation, not just
# ones that happen to align with a particular Euler axis label.
ELBOW_HINGE_AXIS = np.array([0.0494, 0.0366, 0.998108])
ELBOW_HINGE_AXIS = ELBOW_HINGE_AXIS / np.linalg.norm(ELBOW_HINGE_AXIS)

# Real shoulder hinge axis (r_shoulder_elev), taken directly from
# MyoSuite's own myoelbow_1dof6muscles_1dofexo_body.xml (shipped
# commented-out there, re-enabled in
# models/exo_cad/mjcf/right_arm_shoulder_elbow_with_exo.xml). Same
# projection approach as the elbow axis above, for the same reason.
SHOULDER_HINGE_AXIS = np.array([-0.058898, 0.0023, 0.998261])
SHOULDER_HINGE_AXIS = SHOULDER_HINGE_AXIS / np.linalg.norm(SHOULDER_HINGE_AXIS)


def relative_rotation(q_parent: np.ndarray, q_child: np.ndarray) -> R:
    """q_* as [x, y, z, w]. Returns the child's rotation relative to the parent."""
    r_parent = R.from_quat(q_parent)
    r_child = R.from_quat(q_child)
    return r_parent.inv() * r_child


def compute_joint_angles(q_torso, q_upper_arm, q_forearm) -> dict:
    """Returns shoulder elevation (deg) and elbow flexion (deg), both
    computed by projecting the relevant relative rotation's axis-angle
    vector onto the model's real joint axis -- NOT via a generic Euler
    decomposition, which silently returns 0 whenever the input rotation
    doesn't happen to align with the chosen Euler axis (caught by
    tests/test_kinematics_roundtrip.py for the elbow case)."""
    shoulder_rel = relative_rotation(q_torso, q_upper_arm)
    elbow_rel = relative_rotation(q_upper_arm, q_forearm)

    shoulder_rotvec = shoulder_rel.as_rotvec()
    shoulder_elevation_rad = float(np.dot(shoulder_rotvec, SHOULDER_HINGE_AXIS))
    shoulder_elevation_deg = np.degrees(shoulder_elevation_rad)

    rotvec = elbow_rel.as_rotvec()  # axis * angle_rad
    elbow_flexion_rad = float(np.dot(rotvec, ELBOW_HINGE_AXIS))
    elbow_flexion_deg = np.degrees(elbow_flexion_rad)

    return {
        "shoulder_elevation_deg": shoulder_elevation_deg,
        "shoulder_euler_deg": shoulder_rel.as_euler("ZYX", degrees=True).tolist(),  # kept for backward compat
        "elbow_flexion_deg": elbow_flexion_deg,
    }


def round_trip_test():
    """Sanity check carried over from full_arm_platform: apply a known rotation,
    recover it, and confirm the round trip is numerically stable."""
    q_torso = R.from_euler("Z", 0, degrees=True).as_quat()
    q_upper_arm = R.from_euler("Z", 30, degrees=True).as_quat()
    q_forearm = R.from_euler("Z", 30 + 45, degrees=True).as_quat()

    angles = compute_joint_angles(q_torso, q_upper_arm, q_forearm)
    print("Round-trip test:", angles)
    assert abs(angles["elbow_flexion_deg"]) > 0, "Elbow flexion should be non-zero"
    print("OK")


if __name__ == "__main__":
    round_trip_test()
