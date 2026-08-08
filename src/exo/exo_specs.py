"""
Real hardware specifications for the reference elbow exoskeleton
(Penn Figueroa Robotics Lab, elbow_exoskeleton).
Source: https://github.com/penn-figueroa-lab/elbow_exoskeleton

This module is the single source of truth for actuator limits and ROM.
Every other module (inverse dynamics evaluator, RL reward shaping later,
control panel torque chart) imports these constants instead of
hard-coding numbers, so a spec update only happens in one place.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExoSpecs:
    # --- Actuator: Cubemars AK45-36 KV80 BLDC ---
    torque_continuous_nm: float = 15.0
    torque_peak_nm: float = 24.0

    # --- Range of motion (elbow flexion) ---
    rom_min_deg: float = 0.0
    rom_max_deg: float = 115.0
    rom_max_extended_deg: float = 140.0  # achievable with hardware stop adjustment

    # --- Mass ---
    device_mass_kg: float = 1.100
    control_unit_mass_kg: float = 0.650

    # --- Sensing (reference exo's own sensing — this project's sensing is a superset) ---
    emg_channels: tuple = ("biceps", "triceps")
    imu_locations: tuple = ("elbow",)

    def rom_rad(self):
        import math
        return math.radians(self.rom_min_deg), math.radians(self.rom_max_deg)

    def is_within_continuous(self, torque_nm: float) -> bool:
        return abs(torque_nm) <= self.torque_continuous_nm

    def is_within_peak(self, torque_nm: float) -> bool:
        return abs(torque_nm) <= self.torque_peak_nm

    def classify_torque(self, torque_nm: float) -> str:
        """Returns 'ok' | 'peak_only' | 'exceeds' — used by torque_evaluator and the panel's Torque/Exo tab."""
        t = abs(torque_nm)
        if t <= self.torque_continuous_nm:
            return "ok"
        if t <= self.torque_peak_nm:
            return "peak_only"
        return "exceeds"


EXO = ExoSpecs()

if __name__ == "__main__":
    print(EXO)
    print("Continuous limit (Nm):", EXO.torque_continuous_nm)
    print("Peak limit (Nm):", EXO.torque_peak_nm)
    print("ROM (rad):", EXO.rom_rad())
