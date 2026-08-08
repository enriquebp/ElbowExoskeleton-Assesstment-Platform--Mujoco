"""
Real-time inverse dynamics using the REAL validated bilateral elbow+exo
model (MyoSuite's myoelbow_1dof6muscles_1dofexo.xml, right arm unmodified
+ mirrored left arm -- see models/exo_cad/mjcf/bilateral_elbow_with_exo.xml
and section 5.5 of the master document for how this was built/validated).

This replaces the earlier placeholder that pointed at myoarm_with_exo.xml
(a file that was never actually built -- superseded once the real
MyoSuite model family was discovered). Joint DOFs are looked up BY NAME
(r_elbow_flex / l_elbow_flex), never by hardcoded index, since index
order isn't something to rely on across model edits.

This module answers the project's core question directly: is the
required torque within what the real AK45-36 actuator can deliver
(15 Nm continuous / 24 Nm peak, from src/exo/exo_specs.py)?
"""

import numpy as np
import mujoco

from src.exo.exo_specs import EXO

MODEL_PATH = "models/exo_cad/mjcf/right_arm_with_exo.xml"
GRAVITY_MS2 = 9.81

# TODO(mass-inertia): this model's segment masses/inertias come from
# MyoSuite's own myoelbow_assets.xml (OpenSim-derived), NOT the generic
# anthropometric estimates the original full_arm_platform used -- this
# is actually already the more trustworthy source, but hasn't been
# independently cross-checked against OpenSim yet. Lower priority than
# it was before.

# TODO(shoulder): this model's shoulder is currently FIXED (see master
# document section 5.5.4). Torque numbers below are only valid for
# isolated elbow-flexion scenarios, not reaching/lifting tasks.


class ArmInverseDynamics:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self._hand_body_id = self.model.body("r_ulna_radius_hand").id
        self._wrist_local_offset = self.model.site("wrist").pos.copy()

    def set_elbow_angle(self, side: str, angle_rad: float, vel: float = 0.0, acc: float = 0.0):
        """side: 'r' or 'l'. Sets that side's elbow qpos/qvel/qacc by NAME,
        not by hardcoded index."""
        joint_name = f"{side}_elbow_flex"
        jid = self.model.joint(joint_name).id
        qadr = self.model.jnt_qposadr[jid]
        vadr = self.model.jnt_dofadr[jid]
        self.data.qpos[qadr] = angle_rad
        self.data.qvel[vadr] = vel
        self.data.qacc[vadr] = acc

    def set_hand_load_kg(self, mass_kg: float):
        """Same technique as ShoulderElbowInverseDynamics.set_hand_load_kg()
        -- applies a downward force at the wrist site (not the elbow),
        so the moment arm is physically correct. Works here too since
        this model's r_ulna_radius_hand/wrist site are unchanged from the
        shoulder+elbow model (only the shoulder joint differs)."""
        mujoco.mj_forward(self.model, self.data)  # sync xmat for the current qpos first
        body_xmat = self.data.xmat[self._hand_body_id].reshape(3, 3)
        r_world = body_xmat @ self._wrist_local_offset
        force_world = np.array([0.0, 0.0, -mass_kg * GRAVITY_MS2])
        torque_world = np.cross(r_world, force_world)
        self.data.xfrc_applied[self._hand_body_id, 0:3] = force_world
        self.data.xfrc_applied[self._hand_body_id, 3:6] = torque_world

    def compute_torque(self) -> np.ndarray:
        """Runs mj_inverse() and returns qfrc_inverse (generalized forces/torques,
        one entry per DOF -- for this model, just [r_elbow_flex, l_elbow_flex])."""
        mujoco.mj_inverse(self.model, self.data)
        return self.data.qfrc_inverse.copy()

    def elbow_torque_report(self, side: str) -> dict:
        """side: 'r' or 'l'. Torque required at that elbow joint (static
        gravity-compensation torque, given whatever qpos/qvel/qacc are
        currently set) + exo-capability classification."""
        joint_name = f"{side}_elbow_flex"
        jid = self.model.joint(joint_name).id
        vadr = self.model.jnt_dofadr[jid]

        torque = self.compute_torque()
        elbow_nm = float(torque[vadr])
        return {
            "joint": joint_name,
            "elbow_torque_nm": elbow_nm,
            "classification": EXO.classify_torque(elbow_nm),  # 'ok' | 'peak_only' | 'exceeds'
            "continuous_limit_nm": EXO.torque_continuous_nm,
            "peak_limit_nm": EXO.torque_peak_nm,
        }


def demo_sweep():
    """Sweeps the right elbow through its range at rest (static gravity
    torque only, qvel=qacc=0) and prints the required torque at each
    angle alongside the real AK45-36 classification -- a first concrete
    answer to the project's core question, even before the shoulder DOF
    is added (valid for isolated elbow-flexion scenarios only, per the
    TODO(shoulder) note above)."""
    idyn = ArmInverseDynamics()
    print(f"Model loaded: {MODEL_PATH}")
    print(f"{'angle(deg)':>10} {'torque(Nm)':>12} {'classification':>16}")
    for angle_deg in range(0, 121, 15):
        idyn.set_elbow_angle("r", np.radians(angle_deg))
        mujoco.mj_forward(idyn.model, idyn.data)  # sync derived quantities before mj_inverse
        report = idyn.elbow_torque_report("r")
        print(f"{angle_deg:>10} {report['elbow_torque_nm']:>12.3f} {report['classification']:>16}")
    print("\nNote: static torque only (qvel=qacc=0) -- no dynamic/acceleration")
    print("component yet, and shoulder is fixed (see TODO(shoulder) above).")


if __name__ == "__main__":
    demo_sweep()
