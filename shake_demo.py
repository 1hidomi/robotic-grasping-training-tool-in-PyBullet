import math
import sys

from model.grippers import TwoFingerGripper
from model.objects import Cube
from model.simulation import GraspExecutor, GraspPose
from model.shake_test import ProgressiveShakeTest


def main(gui=True):

    candidates = [
        (0.0, 0.0, 0),
        (0.0, 0.0, 20),
        (-0.04, 0.0, 0),
        (0.01, 0.0, 10),
        (0.05, 0.0, 0)
    ]

    with GraspExecutor(visual=gui) as executor:

        for i, (dx, dy, yaw) in enumerate(candidates, start=1):

            gripper = TwoFingerGripper()
            obj = Cube()

            pose = GraspPose(
                dx, dy, gripper.REACH,
                0.0, 0.0, math.radians(yaw)
            )

            shake_test = ProgressiveShakeTest(verbose=True)

            print(f"\nGrasp {i}", flush=True)

            result = executor.execute(
                gripper,
                obj,
                pose,
                shake_test=shake_test
            )

            print(f"Lift success: {result.success}")
            print(f"Force survived: {shake_test.force_newtons:.2f} N")
            print(f"Shake score: {result.shake_score:.3f}")
            print(f"Slipped: {shake_test.slipped}")

        if gui:
            input("Press Enter to quit...")


if __name__ == "__main__":
    main(gui="--headless" not in sys.argv)