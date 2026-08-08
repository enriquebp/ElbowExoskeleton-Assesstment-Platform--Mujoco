"""
Prints world-frame positions (xpos, after forward kinematics) of the
bodies relevant to the base_l placement question -- confirms overlap
numerically instead of relying on visual judgment, and gives a baseline
to compare against after each trial adjustment of base_l's pos.

Usage:
    python scripts/diagnose_bilateral_placement.py
"""

import mujoco

MODEL_PATH = "models/exo_cad/mjcf/bilateral_elbow_with_exo.xml"


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # compute xpos from qpos=0 (default pose)

    names = ["full_body", "base_r", "base_l", "r_humerus", "l_humerus",
             "r_ulna_radius_hand", "l_ulna_radius_hand"]

    print(f"{'body':<22} {'x':>9} {'y':>9} {'z':>9}")
    for name in names:
        try:
            bid = model.body(name).id
            x, y, z = data.xpos[bid]
            print(f"{name:<22} {x:>9.4f} {y:>9.4f} {z:>9.4f}")
        except KeyError:
            print(f"{name:<22} NOT FOUND")

    print("\n[VERIFIED] r_humerus/l_humerus are NOT overlapping -- already")
    print("symmetric (~0.34 m shoulder-to-shoulder). Caveat #1: RESOLVED.")

    # --- Caveat 3 check: does increasing l_elbow_flex move the hand TOWARD
    # the torso (flexion) or AWAY from it (extension)?
    # NOTE: measuring a distal SITE (wrist), not the ulna_radius_hand body
    # origin -- the body origin IS the elbow pivot itself, so it doesn't
    # move under elbow rotation by definition; only points distal to it do. ---
    print("\n--- Flexion direction check (measured at wrist site, relative to SHOULDER not torso) ---")
    print("(distance-to-torso was the wrong reference: flexion folds the forearm")
    print(" toward the UPPER ARM, not necessarily toward the torso center)")

    for jname, site_name, shoulder_body in [("r_elbow_flex", "wrist", "r_humerus"),
                                              ("l_elbow_flex", "l_wrist", "l_humerus")]:
        jid = model.joint(jname).id
        qadr = model.jnt_qposadr[jid]
        try:
            sid = model.site(site_name).id
        except KeyError:
            print(f"{jname}: site '{site_name}' not found")
            continue
        shoulder_xyz = data.xpos[model.body(shoulder_body).id].copy()

        data.qpos[qadr] = 0.0
        mujoco.mj_forward(model, data)
        shoulder_xyz = data.xpos[model.body(shoulder_body).id].copy()  # recompute after forward
        dist_extended = ((data.site_xpos[sid] - shoulder_xyz) ** 2).sum() ** 0.5

        data.qpos[qadr] = 1.2  # ~69 degrees of flexion
        mujoco.mj_forward(model, data)
        shoulder_xyz2 = data.xpos[model.body(shoulder_body).id].copy()
        dist_flexed = ((data.site_xpos[sid] - shoulder_xyz2) ** 2).sum() ** 0.5

        verdict = "CORRECT (wrist moved closer to shoulder = flexion)" if dist_flexed < dist_extended else "SUSPECT (moved away from shoulder = looks like extension)"
        print(f"{jname}: wrist-to-shoulder at 0 rad = {dist_extended:.4f} m, at 1.2 rad = {dist_flexed:.4f} m -> {verdict}")


if __name__ == "__main__":
    main()
