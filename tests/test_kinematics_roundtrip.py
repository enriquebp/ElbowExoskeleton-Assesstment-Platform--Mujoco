from scipy.spatial.transform import Rotation as R
from src.kinematics.arm_kinematics import compute_joint_angles


def test_elbow_flexion_nonzero_for_known_rotation():
    q_torso = R.from_euler("Z", 0, degrees=True).as_quat()
    q_upper_arm = R.from_euler("Z", 30, degrees=True).as_quat()
    q_forearm = R.from_euler("Z", 30 + 45, degrees=True).as_quat()

    angles = compute_joint_angles(q_torso, q_upper_arm, q_forearm)
    assert abs(angles["elbow_flexion_deg"]) > 0


def test_zero_rotation_gives_zero_flexion():
    q = R.identity().as_quat()
    angles = compute_joint_angles(q, q, q)
    assert abs(angles["elbow_flexion_deg"]) < 1e-6
