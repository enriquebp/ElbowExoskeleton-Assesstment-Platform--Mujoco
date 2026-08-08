# Engineering Notes

This file preserves the detailed, chronological troubleshooting history
of `exo_elbow_platform` — real bugs found, root causes, and how they
were fixed. It's here for anyone continuing this work (including future
you) who hits something that looks similar. For a clean setup/usage
guide, see the main [README.md](../README.md) instead.

For the full narrative (why each stage exists, not just what broke),
see the two companion documents in `docs/reports/`:
`OmnivEXO_Documento_Maestro_Bilingue.docx` (whole-project) and
`OmnivEXO_Brazo_Completo_Hombro_Codo_Bilingue.docx` (shoulder+elbow stage).

## 1. Un-recentered STL file

**Symptom:** the forearm exo CAD piece rendered over a meter away from the elbow, in an apparently nonsensical location, even with a correctly-authored `pos` in the model XML.

**Diagnosis:** `Forearm_linkage_assembly.STL`'s raw vertex data was still positioned at its original coordinates from within the *full SolidWorks assembly* it was exported from, rather than recentered to the part's own local origin — unlike `Upper_arm_linkage_-_Right.STL`, which had already been exported cleanly. Confirmed by parsing the STL's raw triangle data directly (no CAD software needed) and matching its bounding-box minimum almost exactly against the nonsensical `geom_pos` MuJoCo was reporting.

**Fix:** wrote a small script to parse the binary STL, subtract the bounding-box minimum from every vertex, and write out a recentered copy. `models/exo_cad/mjcf/*.xml` reference the recentered file. If you fetch a different STL revision and hit the same symptom (a piece rendering hundreds of mm from where it should be), check whether its bounding box starts near the origin — if not, it needs the same treatment.

**Lesson:** don't assume "same part, from the same repo" means "same export convention" — check each file's own geometry before trusting it.

## 2. A MuJoCo mesh-compilation quirk (worked around, not fully explained)

**Symptom:** even after fixing #1, the *rotation* MuJoCo reported for compiled exo mesh geoms didn't match the identity quaternion authored in the XML — and this happened for **both** exo pieces, including the one whose STL was already clean, ruling out a mesh-specific cause.

**What was tried:**
- Hypothesized automatic PCA-based mesh-frame alignment; tested by adding explicit `refpos`/`refquat` to the `<mesh>` definition (MuJoCo's documented way to disable that behavior). No change — ruled out.
- Confirmed the discrepancy was deterministic and reproducible in complete isolation (a minimal standalone model with just the one mesh, nothing else from the full model) — so it's not an interaction with the rest of the model (defaults, includes, compiler flags).
- The root cause was not fully identified. Given the recentering fix in #1 already removed most of the practical impact (position error dropped from >1.5 m to ~6 cm), further root-causing was deprioritized.

**Fix (workaround, not a root-cause fix):** rendering for the exo overlay pieces no longer trusts MuJoCo's compiled `model.geom_pos`/`model.geom_quat` at all. `src/exo/exo_overlay.py` reads calibrated local pos/quat from `calibration_state.json` and computes the world-frame transform itself from the parent body's live pose every frame, writing directly into `data.geom_xpos`/`data.geom_xmat`. The calibration tool (`calibrate_exo_alignment.py`) uses the identical technique, so what you calibrate is exactly what renders everywhere, regardless of the underlying MuJoCo behavior.

**If you want to actually root-cause this:** `src/calibration/isolated_mesh_test.py` and `check_geom_pos.py` are the isolated repro scripts already built for this — a good starting point.

## 3. Kinematics axis bug (caught by pytest)

**Symptom:** `tests/test_kinematics_roundtrip.py::test_elbow_flexion_nonzero_for_known_rotation` failed — a synthetic 45° rotation about a known axis produced 0° computed flexion.

**Diagnosis:** the original implementation extracted elbow flexion from one component of a `ZYX` Euler decomposition of the relative rotation. That silently returns 0 whenever the input rotation doesn't happen to align with the specific Euler axis chosen — which is exactly what the test's synthetic rotation (about Z) did, since the code was reading the *Y* component.

**Fix:** compute flexion by projecting the relative rotation's axis-angle vector onto the model's **real** elbow hinge axis (taken directly from the MJCF, not guessed) — robust to any input rotation, not just ones that happen to align with a chosen Euler axis label. The same fix was applied to the shoulder-elevation computation once that joint was added, using its own real axis.

**Lesson:** a placeholder that "usually works" for the specific test cases you happen to try is not the same as a correct implementation — this one shipped with a comment flagging it as unverified, and the test suite caught it as soon as it was actually exercised against the real project rather than in isolation.

## 4. A race condition in the control panel

**Symptom:** switching between live sensors and manual-pose mode (or back) sometimes required clicking "Stop" before the next action would work correctly — otherwise the new mode would silently fail to take effect, or angles would look inconsistent.

**Diagnosis:** `stop_sensors_and_bridge()` set a `threading.Event` to signal the background thread to stop, then immediately returned — without confirming the old thread had actually exited before the caller went on to clear the event and start a new thread. If the old thread's next loop check happened *after* the event was already cleared by the new start, it never noticed the stop request and kept running — leaving two threads publishing to the same LSL stream names simultaneously.

**Fix:** `stop_sensors_and_bridge()` now `join()`s the previous thread (with a timeout) before returning, and every "start" path (`start_sensors_and_bridge`, `start_manual_pose`, `launch_3d_viewer`) calls the corresponding stop function unconditionally first, rather than trying to track whether something was already running and skip cleanup if so.

**Lesson:** clearing a stop signal immediately after setting it does not guarantee the thing you're stopping has actually noticed — always wait for confirmation (`join()`, `poll()`, etc.) before assuming a resource is free to reuse.

## 5. A viewer/panel timeout mismatch

**Symptom:** the panel's live bridge would connect to the mock sensor LSL streams successfully, but the separately-launched 3D viewer would fall back to idle-sweep animation ("no sensors found"), especially right after clicking the panel's one-click "Launch 3D Viewer" button.

**Diagnosis:** the panel's bridge waited up to 15s for LSL streams to resolve; the viewer's independent search only waited 5s by default. If the viewer was launched at roughly the same time as sensors were starting, its shorter window could expire before the streams were actually discoverable.

**Fix:** matched the viewer's default timeout to the panel's (15s).

## 6. Load slider silently doing nothing in "Elbow only" mode

**Symptom:** the hand-held load slider had no effect when the panel was in "Elbow only" mode, and the control was hidden there entirely.

**Diagnosis:** `set_hand_load_kg()` (which applies a downward force at the wrist with the correct moment arm) had only ever been implemented on `ShoulderElbowInverseDynamics`. The elbow-only `ArmInverseDynamics` class had no equivalent method, so the load control was conditionally hidden for that mode rather than actually wired up.

**Fix:** added the same wrist-site force application to `ArmInverseDynamics`, and made the load slider always visible/functional in both modes.
