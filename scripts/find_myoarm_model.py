"""
Run this once inside your exo_elbow_platform conda env to answer two
questions before we wire the model in:

  1) What is the real XML path behind 'myoArmReachRandom-v0'?
  2) Does it include a LEFT arm, a RIGHT arm, or both?
     (myoArmReachRandom-v0 is a single-arm task in most MyoSuite releases
      -- this confirms it instead of assuming it either way.)

Usage:
    python scripts/find_myoarm_model.py
"""

import mujoco

try:
    import gymnasium as gym
except ImportError:
    import gym

import myosuite  # noqa: F401  (registers the envs on import)


def main():
    spec = gym.spec("myoArmReachRandom-v0")
    model_path = spec.kwargs.get("model_path")
    print("Registered kwargs:", spec.kwargs)

    if not model_path:
        print("model_path not found in spec.kwargs -- inspect spec.kwargs above manually.")
        return

    print("\nResolved model_path (relative to myosuite package):", model_path)

    # Try to load it directly to list bodies -- this tells us arm-side coverage.
    import os
    myosuite_dir = os.path.dirname(myosuite.__file__)
    full_path = os.path.join(myosuite_dir, model_path.lstrip("/\\"))
    print("Full path guess:", full_path)

    if not os.path.exists(full_path):
        print("^ that path doesn't exist as-is -- model_path may already be absolute, or")
        print("  MyoSuite may resolve it differently. Try: print(spec.kwargs) above and")
        print("  search myosuite/simhive or myosuite/envs/myo/assets for the .xml by name.")
        return

    model = mujoco.MjModel.from_xml_path(full_path)
    body_names = [model.body(i).name for i in range(model.nbody)]
    print(f"\nTotal bodies: {len(body_names)}")
    print("Body names:", body_names)

    has_left = any("_l" in n.lower() or "left" in n.lower() for n in body_names)
    has_right = any("_r" in n.lower() or "right" in n.lower() for n in body_names)
    print(f"\nLeft-arm bodies detected: {has_left}")
    print(f"Right-arm bodies detected: {has_right}")
    if has_left and has_right:
        print("=> Bilateral model. Both exo overlays can attach directly.")
    elif has_right and not has_left:
        print("=> Single (right) arm model. For a left arm too, we'd need a second")
        print("   model instance (mirrored) or a different bimanual MyoSuite env --")
        print("   let's decide once you see this output.")
    elif has_left and not has_right:
        print("=> Single (left) arm model.")
    else:
        print("=> Could not auto-detect side from body names -- paste the body_names")
        print("   list back and we'll figure out the mapping manually.")


if __name__ == "__main__":
    main()
