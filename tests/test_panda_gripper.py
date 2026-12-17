import pytest

from model.grippers import Gripper, PandaGripper
from model.objects import Cube
from model.simulation import GraspExecutor, GraspPose


def test_panda_gripper_executes_through_grasp_executor():
    gripper = PandaGripper()
    assert isinstance(gripper, Gripper)

    with GraspExecutor() as executor:
        result = executor.execute(
            gripper, Cube(), GraspPose(0, 0, 0.03, 0, 0, 0)
        )

    assert result.success is True
    assert result.gripper_name == "panda_gripper"
    assert len(result.joint_angles) == 9
    assert result.pose.to_features() == pytest.approx(
        [0, 0, 0.03, 0, 0, 0], abs=0.02
    )
