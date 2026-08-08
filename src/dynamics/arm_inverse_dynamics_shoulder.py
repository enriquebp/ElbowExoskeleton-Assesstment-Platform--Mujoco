"""
Real-time inverse dynamics for the SHOULDER+ELBOW model
(right_arm_shoulder_elbow_with_exo.xml) -- the elbow-only pipeline
(src/dynamics/arm_inverse_dynamics.py, right_arm_with_exo.xml) is left
untouched so existing, already-validated results stay reproducible;
this is a parallel module, not a replacement.

Reports torque at BOTH r_shoulder_elev and r_elbow_flex. Only elbow
torque is meaningful to compare against the AK45-36 (this project's exo
is elbow-only) -- shoulder torque is reported for context/comparison
against the fixed-shoulder numbers from Stage 3, not against any
hardware limit.
"""

import numpy as np
import mujoco

from src.exo.exo_specs import EXO

MODEL_PATH = "models/exo_cad/mjcf/right_arm_shoulder_elbow_with_exo.xml"
GRAVITY_MS2 = 9.81


class ShoulderElbowInverseDynamics:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self._hand_body_id = self.model.body("r_ulna_radius_hand").id
        self._wrist_local_offset = self.model.site("wrist").pos.copy()  # local to r_ulna_radius_hand

    def set_joint_angle(self, joint_name: str, angle_rad: float, vel: float = 0.0, acc: float = 0.0):
        jid = self.model.joint(joint_name).id
        qadr = self.model.jnt_qposadr[jid]
        vadr = self.model.jnt_dofadr[jid]
        self.data.qpos[qadr] = angle_rad
        self.data.qvel[vadr] = vel
        self.data.qacc[vadr] = acc

    def set_hand_load_kg(self, mass_kg: float):
        """Applies a downward force (mass_kg * g) at the wrist site --
        NOT at the body origin (which is the elbow) -- so the moment arm
        is physically correct for something actually held in the hand.
        Call this AFTER the current qpos is set and BEFORE mj_forward(),
        since it needs the body's current world orientation to rotate the
        local wrist offset into world frame. Pass mass_kg=0 to clear."""
        mujoco.mj_forward(self.model, self.data)  # sync xmat for the current qpos first
        body_xmat = self.data.xmat[self._hand_body_id].reshape(3, 3)
        r_world = body_xmat @ self._wrist_local_offset  # wrist offset, in world-frame directions

        force_world = np.array([0.0, 0.0, -mass_kg * GRAVITY_MS2])  # straight down
        torque_world = np.cross(r_world, force_world)  # equivalent torque at the body origin

        self.data.xfrc_applied[self._hand_body_id, 0:3] = force_world
        self.data.xfrc_applied[self._hand_body_id, 3:6] = torque_world

    def compute_torque(self) -> np.ndarray:
        mujoco.mj_inverse(self.model, self.data)
        return self.data.qfrc_inverse.copy()

    def full_torque_report(self) -> dict:
        """Torque at both joints. Elbow is classified against the real
        AK45-36; shoulder has no exo assistance in this project, so it's
        reported as a plain number for comparison, not classified."""
        torque = self.compute_torque()

        elbow_vadr = self.model.jnt_dofadr[self.model.joint("r_elbow_flex").id]
        shoulder_vadr = self.model.jnt_dofadr[self.model.joint("r_shoulder_elev").id]

        elbow_nm = float(torque[elbow_vadr])
        shoulder_nm = float(torque[shoulder_vadr])

        return {
            "elbow_torque_nm": elbow_nm,
            "elbow_classification": EXO.classify_torque(elbow_nm),
            "shoulder_torque_nm": shoulder_nm,
            "continuous_limit_nm": EXO.torque_continuous_nm,
            "peak_limit_nm": EXO.torque_peak_nm,
        }


def demo_sweep():
    """Sweeps the shoulder through a reaching motion (0 to 90 deg
    elevation) while the elbow independently sweeps its own range, and
    reports torque at both -- a first look at whether elbow torque
    changes meaningfully once the shoulder actually moves, compared to
    the fixed-shoulder sweep in arm_inverse_dynamics.py (Stage 3.7)."""
    idyn = ShoulderElbowInverseDynamics()
    print(f"Model loaded: {MODEL_PATH}")
    print(f"{'shoulder(deg)':>14} {'elbow(deg)':>11} {'elbow(Nm)':>11} {'class':>10} {'shoulder(Nm)':>13}")
    for shoulder_deg in range(0, 91, 30):
        for elbow_deg in range(0, 121, 60):
            idyn.set_joint_angle("r_shoulder_elev", np.radians(shoulder_deg))
            idyn.set_joint_angle("r_elbow_flex", np.radians(elbow_deg))
            mujoco.mj_forward(idyn.model, idyn.data)
            report = idyn.full_torque_report()
            print(f"{shoulder_deg:>14} {elbow_deg:>11} {report['elbow_torque_nm']:>11.3f} "
                  f"{report['elbow_classification']:>10} {report['shoulder_torque_nm']:>13.3f}")
    print("\nNote: static torque only (qvel=qacc=0), no external task load yet.")


if __name__ == "__main__":
    demo_sweep()
