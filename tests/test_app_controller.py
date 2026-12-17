import pytest
from controller.app_controller import AppController
from model.database import Database


@pytest.fixture
def controller():
    controller = AppController(Database(":memory:"))
    yield controller
    controller.db.close()


def test_login_after_register(controller):
    assert controller.register("alice", "secret") is True
    assert controller.current_user_id is not None
    assert controller.login("alice", "secret") is True


def test_login_with_wrong_password_fails(controller):
    controller.register("alice", "secret")
    assert controller.login("alice", "wrong_password") is False
    assert controller.current_user_id is None


def test_logout_clears_user(controller):
    controller.register("alice", "secret")
    controller.login("alice", "secret")
    controller.logout()
    assert controller.current_user_id is None
    assert controller.my_grasps() == []


def test_my_grasps_only_shows_logged_in_user(controller):
    controller.register("alice", "secret")
    controller.register("bob", "secret")
    bob_id = controller.db.verify_user("bob", "secret")
    controller.db.save_grasp(bob_id, "gripper1", "object1", (1, 2, 3, 0, 0, 0), True)

    controller.login("alice", "secret")
    assert controller.my_grasps() == []

    controller.login("bob", "secret")
    assert len(controller.my_grasps()) == 1


def test_run_grasp_uses_sampler_executes_and_saves_for_current_user(controller, monkeypatch):
    from types import SimpleNamespace

    from model.simulation import GraspPose

    pose = GraspPose(0.1, 0.2, 0.3, 0.0, 0.1, 0.2)

    class FakeSampler:
        def __init__(self, gripper, seed):
            assert gripper.__class__.__name__ == "ThreeFingerGripper"
            assert seed is None

        def sample(self, count):
            assert count == 1
            return [pose]

    class FakeExecutor:
        def __init__(self, visual=False):
            assert visual is False  # no window unless the tick box is ticked

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, gripper, obj, sampled_pose):
            assert obj.__class__.__name__ == "Cylinder"
            assert sampled_pose is pose
            return SimpleNamespace(
                pose=pose,
                success=True,
                shake_score=None,
                gripper_name=gripper.name,
                object_name="cylinder",
            )

    monkeypatch.setattr("controller.app_controller.GraspSampler", FakeSampler)
    monkeypatch.setattr("controller.app_controller.GraspExecutor", FakeExecutor)
    controller.register("alice", "secret")

    result = controller.run_grasp("ThreeFingerGripper", "Cylinder")

    assert result["success"] is True
    assert result["pose"] == tuple(pose.to_features())
    grasp = controller.my_grasps()[0]
    assert grasp["gripper"] == "three_finger_gripper"
    assert grasp["object"] == "cylinder"
    assert grasp["success"] == 1


def test_generate_dataset_collects_and_saves_per_user(controller, monkeypatch, tmp_path):
    import pandas as pd

    collected = pd.DataFrame([{"x": 1.0, "y": 0.0, "z": 0.1, "roll": 0.0,
                               "pitch": 0.0, "yaw": 0.0, "success": 1}])
    calls = {}

    def fake_collect(gripper, obj, n, seed):
        calls["collect"] = (gripper.__class__.__name__, obj.__class__.__name__, n, seed)
        return collected

    def fake_save(dataset, filename):
        calls["save"] = (dataset, filename)
        return tmp_path / filename

    monkeypatch.setattr("controller.app_controller.collect", fake_collect)
    monkeypatch.setattr("controller.app_controller.save", fake_save)
    controller.register("alice", "secret")

    result = controller.generate_dataset(8, "ThreeFingerGripper", "Cylinder")

    assert calls["collect"] == ("ThreeFingerGripper", "Cylinder", 8, None)
    dataset, filename = calls["save"]
    assert dataset is collected
    assert filename.startswith("dataset_user_1_") and filename.endswith(".csv")
    assert result == {"rows": 1, "path": str(tmp_path / filename)}
    grasp = controller.my_grasps()[0]   # dataset grasps are saved to the database
    assert (grasp["gripper"], grasp["object"], grasp["success"]) == ("three_finger_gripper", "cylinder", 1)


def test_panda_gripper_is_available_through_the_shared_gripper_interface():
    from model.grippers import Gripper, PandaGripper

    gripper = AppController._make_gripper("PandaGripper")

    assert isinstance(gripper, Gripper)
    assert isinstance(gripper, PandaGripper)


def test_generate_reports_saves_pngs_of_the_users_grasps(controller, tmp_path):
    controller.register("alice", "secret")
    controller.db.save_grasp(
        controller.current_user_id, "gripper1", "object1", (1, 2, 3, 0, 0, 0), True
    )

    result = controller.generate_reports(str(tmp_path))

    assert result["source"] == "your saved grasps"
    assert (tmp_path / "success_rate.png").exists()
    assert (tmp_path / "grasp_distribution.png").exists()


def test_generate_reports_needs_login(controller, tmp_path):
    with pytest.raises(RuntimeError, match="Log in"):
        controller.generate_reports(str(tmp_path))


def test_view_does_not_import_the_model():
    import config

    code = (config.ROOT_DIR / "view" / "app.py").read_text(encoding="utf-8")
    assert "from model" not in code
    assert "import model" not in code
