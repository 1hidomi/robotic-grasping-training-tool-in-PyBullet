"""Demo: run one PR2 grasp on the cube or cylinder and print the result.

Run from the repo's top folder:
    python run_simulation.py          # grasp straight down onto the cube
    python run_simulation.py --miss   # shifted 5 cm sideways -> should fail
    python run_simulation.py --cylinder

"""

import sys

from model.grippers import TwoFingerGripper
from model.objects import Cube, Cylinder
from model.simulation import GraspExecutor, GraspPose


def main(gui=True, miss=False, object_type=Cube):
    obj = object_type()
    # Roll = pitch = yaw = 0 means fingers
    # pointing straight down (the "grasp frame")
    grasp_z = TwoFingerGripper.REACH
    pose = GraspPose(x=0.05 if miss else 0.0, y=0.0, z=grasp_z,
                     roll=0.0, pitch=0.0, yaw=0.0)

    with GraspExecutor(visual=gui) as executor:
        result = executor.execute(TwoFingerGripper(), obj, pose)
        print(f"{result.gripper_name} on {result.object_name}: "
              f"{'SUCCESS' if result.success else 'FAILURE'}")
        print("Measured pose (relative to object):",
              [round(v, 3) for v in result.pose.to_features()])
        if gui:
            input("Press Enter to quit...")
    return result


if __name__ == "__main__":
    main(
        miss="--miss" in sys.argv,
        object_type=Cylinder if "--cylinder" in sys.argv else Cube,
    )
