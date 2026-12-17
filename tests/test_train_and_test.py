import shutil
from pathlib import Path

import pandas as pd
import pytest
from types import SimpleNamespace

import config
from controller.app_controller import AppController
from model.database import Database

SAMPLE_CSV = config.ROOT_DIR / "assets" / "sample" / "sample_dataset.csv"


class FakeEvaluator:
    """Stands in for the real Evaluator so no simulation runs.
    Records what it was given so tests can check it."""
    last = None

    def __init__(self, classifier, gripper, obj):
        self.classifier = classifier
        self.gripper = gripper
        self.obj = obj
        FakeEvaluator.last = self

    def evaluate(self, n):
        return 0.9

class FakeGA:
    """Stands in for the real GeneticAlgorithm so no simulation runs.
    Records what it was given so tests can check it."""
    last = None

    def __init__(self, gripper, obj, seed=None):
        self.gripper = gripper
        self.obj = obj
        FakeGA.last = self

    def run(self, population_size, generations):
        self.population_size = population_size
        self.generations = generations
        return {"best_poses": [(0, 0, 0, 0, 0, 0)], "best_score_per_gen": [0.5], "best_genes_per_gen": [(0.0, 1.0, 0.3, 0.0)]}


@pytest.fixture
def controller(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)   # never touch the real data/ folder
    monkeypatch.setattr("controller.app_controller.Evaluator", FakeEvaluator)
    monkeypatch.setattr("controller.app_controller.GeneticAlgorithm", FakeGA)
    controller = AppController(Database(":memory:"))
    controller.register("alice", "secret")
    yield controller
    controller.db.close()


def put_dataset_on_disk(controller):
    """Copy the sample dataset to where train_model looks for this user's dataset."""
    path = config.DATA_DIR / f"dataset_user_{controller.current_user_id}.csv"
    shutil.copy(SAMPLE_CSV, path)


def fake_generate_dataset(controller, monkeypatch, gripper="TwoFingerGripper", obj="Cube"):
    """Run the real generate_dataset, but with the sample CSV instead of a simulation."""
    monkeypatch.setattr("controller.app_controller.collect",
                        lambda gripper, obj, n, seed: pd.read_csv(SAMPLE_CSV))
    controller.generate_dataset(30, gripper, obj)


def test_train_before_generate_dataset_fails(controller):
    put_dataset_on_disk(controller)   # old CSV is there, like after a restart
    with pytest.raises(RuntimeError, match="Generate a dataset first"):
        controller.train_model()


def test_run_test_before_train_fails(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    with pytest.raises(RuntimeError, match="Train a model first"):
        controller.run_test(10)


def test_train_saves_model_and_run_test_uses_dataset_gripper_and_object(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch, "ThreeFingerGripper", "Cylinder")

    accuracy = controller.train_model()
    assert 0 <= accuracy <= 1
    model = controller.my_models()[0]
    assert Path(model["path"]).exists()
    assert (model["gripper"], model["object"]) == ("ThreeFingerGripper", "Cylinder")
    assert model["classifier"] == "SVMClassifier"   # the default

    assert controller.run_test(10) == 0.9
    assert FakeEvaluator.last.gripper.__class__.__name__ == "ThreeFingerGripper"
    assert FakeEvaluator.last.obj.__class__.__name__ == "Cylinder"
    assert FakeEvaluator.last.classifier is controller.classifier


def test_new_dataset_resets_trained_model(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model()
    fake_generate_dataset(controller, monkeypatch, "TwoFingerGripper", "Cylinder")
    with pytest.raises(RuntimeError, match="Train a model first"):
        controller.run_test(10)


def test_logout_clears_model_so_next_user_cannot_use_it(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model()
    controller.logout()

    controller.register("bob", "secret")
    with pytest.raises(RuntimeError, match="Train a model first"):
        controller.run_test(10)

def test_run_ga_uses_chosen_gripper_and_object(controller):
    result = controller.run_ga("ThreeFingerGripper", "Cylinder")

    assert result == {"best_poses": [(0, 0, 0, 0, 0, 0)], "best_score_per_gen": [0.5], "best_genes_per_gen": [(0.0, 1.0, 0.3, 0.0)]}
    assert FakeGA.last.gripper.__class__.__name__ == "ThreeFingerGripper"
    assert FakeGA.last.obj.__class__.__name__ == "Cylinder"


def test_run_ga_defaults_when_gui_passes_nothing(controller):
    controller.run_ga()

    assert FakeGA.last.gripper.__class__.__name__ == "TwoFingerGripper"
    assert FakeGA.last.obj.__class__.__name__ == "Cube"


def test_run_ga_requires_login(controller):
    controller.logout()
    with pytest.raises(RuntimeError):
        controller.run_ga()


def test_run_ga_rejects_unknown_gripper(controller):
    with pytest.raises(ValueError, match="Unknown gripper"):
        controller.run_ga("Spoon", "Cube")

class FakeExecutor:
    """Stands in for GraspExecutor so no PyBullet window opens.
    Records what it was given so tests can check it."""
    last = None

    def __init__(self, visual=False):
        self.visual = visual
        FakeExecutor.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, gripper, obj, pose, shake_test=None):
        self.gripper = gripper
        self.obj = obj
        self.pose = pose
        self.shake_test = shake_test
        return SimpleNamespace(success=True)


def test_show_best_grasp_before_run_ga_fails(controller):
    with pytest.raises(RuntimeError, match="Run the genetic algorithm first"):
        controller.show_best_grasp()


def test_show_best_grasp_replays_ga_result_in_a_window(controller, monkeypatch):
    monkeypatch.setattr("controller.app_controller.GraspExecutor", FakeExecutor)
    controller.run_ga("ThreeFingerGripper", "Cylinder")

    result = controller.show_best_grasp()

    assert result["success"] is True
    assert FakeExecutor.last.visual is True
    assert FakeExecutor.last.gripper.__class__.__name__ == "ThreeFingerGripper"
    assert FakeExecutor.last.obj.__class__.__name__ == "Cylinder"
    assert FakeExecutor.last.shake_test is not None


def test_show_best_grasp_after_logout_fails(controller):
    controller.run_ga()
    controller.logout()
    with pytest.raises(RuntimeError):
        controller.show_best_grasp()


def test_show_best_grasp_does_not_save_to_my_grasps(controller, monkeypatch):
    monkeypatch.setattr("controller.app_controller.GraspExecutor", FakeExecutor)
    controller.run_ga()
    controller.show_best_grasp()
    assert controller.my_grasps() == []

def test_train_uses_chosen_classifier(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model("Logistic Regression")
    assert controller.my_models()[0]["classifier"] == "LogisticRegressionClassifier"


def test_train_rejects_unknown_classifier(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    with pytest.raises(ValueError, match="Unknown classifier"):
        controller.train_model("Random Forest")


def test_activity_log_records_actions_per_user(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model()
    actions = [row["action"] for row in controller.my_activity()]
    assert actions[0] == "registered"
    assert any(action.startswith("trained SVMClassifier") for action in actions)

    controller.register("bob", "secret")
    assert [row["action"] for row in controller.my_activity()] == ["registered"]


def test_reports_include_stats_and_ga_plot(controller, monkeypatch, tmp_path):
    fake_generate_dataset(controller, monkeypatch, "ThreeFingerGripper", "Cylinder")
    controller.run_ga()

    result = controller.generate_reports(str(tmp_path))

    assert result["total_grasps"] == 30
    assert result["stats"][0]["gripper"] == "three_finger_gripper"
    assert 0 <= result["stats"][0]["success_rate"] <= 1
    assert (tmp_path / "ga_progress.png").exists()


def test_saved_data_is_still_there_after_logging_back_in(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model()
    controller.logout()

    controller.login("alice", "secret")
    assert len(controller.my_grasps()) == 30
    assert len(controller.my_models()) == 1


def test_users_can_delete_their_own_grasps_and_models(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    controller.train_model()
    grasp_id = controller.my_grasps()[0]["id"]
    model = controller.my_models()[0]

    assert controller.delete_grasp(grasp_id) is True
    assert controller.delete_model(model["id"]) is True
    assert len(controller.my_grasps()) == 29
    assert controller.my_models() == []
    assert not Path(model["path"]).exists()   # the model file is removed too


def test_users_cannot_delete_another_users_data(controller, monkeypatch):
    fake_generate_dataset(controller, monkeypatch)
    alice_grasp = controller.my_grasps()[0]["id"]

    controller.register("bob", "secret")
    with pytest.raises(ValueError, match="No grasp"):
        controller.delete_grasp(alice_grasp)

    controller.login("alice", "secret")
    assert len(controller.my_grasps()) == 30
