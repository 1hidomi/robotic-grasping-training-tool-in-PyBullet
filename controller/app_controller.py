import time
from pathlib import Path

import pandas as pd
import config

from controller.base_controller import BaseController
from model.classifier import LogisticRegressionClassifier, NeuralNetworkClassifier, SVMClassifier
from model.database import Database
from model.data_collection import collect, save
from model.evaluation import Evaluator
from model.grippers import PandaGripper, ThreeFingerGripper, TwoFingerGripper
from model.objects import Cube, Cylinder
from model.reporting import create_reports, plot_ga_progress
from model.sampling import GraspSampler, pose_from_spherical
from model.shake_test import ProgressiveShakeTest
from model.simulation import GraspExecutor
from model.genetic import GeneticAlgorithm

class AppController(BaseController):
    def __init__(self, database=None):
        self.db = database if database is not None else Database()
        self.current_user_id = None
        self.classifier = None
        self.dataset_path = None
        self.gripper = None
        self.object = None
        self.ga_result = None
        self.ga_gripper = None
        self.ga_object = None

    def login(self, username, password):
        self.logout()
        self.current_user_id = self.db.verify_user(username, password)
        if self.current_user_id is not None:
            self._log("logged in")
        return self.current_user_id is not None

    def register(self, username, password):
        self.logout()
        if not self.db.add_user(username, password):
            return False
        self.current_user_id = self.db.verify_user(username, password)
        if self.current_user_id is not None:
            self._log("registered")
        return self.current_user_id is not None

    def logout(self):
        if self.current_user_id is not None:
            self._log("logged out")
        self.current_user_id = None
        self.classifier = None
        self.dataset_path = None
        self.gripper = None
        self.object = None
        self.ga_result = None
        self.ga_gripper = None
        self.ga_object = None
        return True

    def run_grasp(self, gripper_name, object_name, show=False):
        user_id = self._require_login()
        gripper = self._make_gripper(gripper_name)
        obj = self._make_object(object_name)
        pose = GraspSampler(gripper, seed=None).sample(1)[0]

        with GraspExecutor(visual=show) as executor:
            result = executor.execute(gripper, obj, pose)

        features = tuple(result.pose.to_features())
        self.db.save_grasp(
            user_id,
            result.gripper_name,
            result.object_name,
            features,
            result.success,
            result.shake_score,
        )
        self._log(f"ran a grasp: {gripper_name} on {object_name}")
        return {
            "success": result.success,
            "pose": features,
            "shake_score": result.shake_score,
            "gripper": result.gripper_name,
            "object": result.object_name,
        }

    def generate_dataset(
        self, n, gripper_name="TwoFingerGripper", object_name="Cube"
    ):
        user_id = self._require_login()
        gripper = self._make_gripper(gripper_name)
        obj = self._make_object(object_name)
        dataset = collect(gripper, obj, n=n, seed=None)
        path = save(dataset, filename=f"dataset_user_{user_id}_{time.strftime('%Y%m%d-%H%M%S')}.csv")
        for row in dataset.itertuples(index=False):
            pose = (row.x, row.y, row.z, row.roll, row.pitch, row.yaw)
            self.db.save_grasp(user_id, gripper.name, type(obj).__name__.lower(), pose, int(row.success))
        self.dataset_path = path
        self.gripper = gripper_name
        self.object = object_name
        self.classifier = None
        self._log(f"generated a {len(dataset)}-grasp dataset: {gripper_name} on {object_name}")
        return {"rows": len(dataset), "path": str(path)}

    def train_model(self, classifier_name="SVM"):
        user_id = self._require_login()
        # Read the dataset generated this session. If there isn't one, raise an error
        if self.dataset_path is None or not Path(self.dataset_path).exists():
            raise RuntimeError("Generate a dataset first.")
        user_data = pd.read_csv(self.dataset_path)
        classifier = self._make_classifier(classifier_name)(user_data)
        accuracy = classifier.train_repeated()
        # Save the model to data/model_user_<id>.joblib and record it
        model_path = config.DATA_DIR / f"model_user_{user_id}.joblib"
        classifier.save(model_path)
        self.db.save_model(user_id, model_path, accuracy,
                           self.gripper, self.object, type(classifier).__name__)
        # Store it as self.classifier for run_test, then return accuracy
        self.classifier = classifier
        self._log(f"trained {type(classifier).__name__} (accuracy {accuracy:.2f})")
        return accuracy
    
    def run_test(self, n):
        self._require_login()
        if self.classifier is None:
            raise RuntimeError("Train a model first.")
        gripper = self._make_gripper(self.gripper)
        obj = self._make_object(self.object)
        accuracy = Evaluator(self.classifier, gripper, obj).evaluate(n)
        self._log(f"tested the model on {n} grasps (accuracy {accuracy:.2f})")
        return accuracy

    def run_ga(self, gripper_name="TwoFingerGripper", object_name="Cube"):
        self._require_login()
        gripper = self._make_gripper(gripper_name)
        obj = self._make_object(object_name)
        result = GeneticAlgorithm(gripper, obj, seed=None).run(population_size=12, generations=8)
        self.ga_result = result
        self.ga_gripper = gripper_name
        self.ga_object = object_name
        self._log(f"ran the genetic algorithm: {gripper_name} on {object_name}")
        return result


    def my_grasps(self):
        if self.current_user_id is None:
            return []
        return self.db.get_grasps(self.current_user_id)

    def my_models(self):
        if self.current_user_id is None:
            return []
        return self.db.get_models(self.current_user_id)

    def delete_grasp(self, grasp_id):
        user_id = self._require_login()
        if not self.db.delete_grasp(user_id, grasp_id):
            raise ValueError("No grasp with that ID in your account.")
        self._log(f"deleted grasp {grasp_id}")
        return True

    def delete_model(self, model_id):
        user_id = self._require_login()
        path = self.db.delete_model(user_id, model_id)
        if path is None:
            raise ValueError("No model with that ID in your account.")
        Path(path).unlink(missing_ok=True)
        self._log(f"deleted model {model_id}")
        return True

    def my_activity(self):
        if self.current_user_id is None:
            return []
        return self.db.get_activity(self.current_user_id)

    def generate_reports(self, output_dir):
        """Save PNG reports of the logged-in user's grasps in output_dir."""
        user_id = self._require_login()
        if not output_dir.strip():
            raise ValueError("Choose an output directory in Settings.")
        output_dir = Path(output_dir.strip()).expanduser()
        result = create_reports(self.db.get_grasps(user_id), output_dir)
        if self.ga_result is not None:
            path = plot_ga_progress(self.ga_result["best_score_per_gen"], output_dir / "ga_progress.png")
            result["reports"].append(str(path))
        result["stats"] = self.db.get_grasp_stats(user_id)
        result["total_grasps"] = sum(row["grasps"] for row in result["stats"])
        result["activity_count"] = len(self.db.get_activity(user_id))
        self._log("generated reports")
        return result

    def show_best_grasp(self):
        self._require_login()
        if self.ga_result is None:
            raise RuntimeError("Run the genetic algorithm first.")
        genes = self.ga_result["best_genes_per_gen"][-1]
        pose = pose_from_spherical(*genes)
        gripper = self._make_gripper(self.ga_gripper)
        obj = self._make_object(self.ga_object)
        with GraspExecutor(visual=True) as executor:
            result = executor.execute(gripper, obj, pose, shake_test=ProgressiveShakeTest())
        self._log("viewed the best grasp")
        return {"success": result.success, "pose": tuple(pose.to_features())}

    def _log(self, action):
        self.db.log_activity(self.current_user_id, action)

    def _require_login(self):
        if self.current_user_id is None:
            raise RuntimeError("Log in before using grasp and dataset features.")
        return self.current_user_id

    @staticmethod
    def _make_gripper(name):
        grippers = {
            "twofingergripper": TwoFingerGripper,
            "two_finger_gripper": TwoFingerGripper,
            "threefingergripper": ThreeFingerGripper,
            "three_finger_gripper": ThreeFingerGripper,
            "pandagripper": PandaGripper,
            "panda_gripper": PandaGripper,
            "panda": PandaGripper,
        }
        try:
            return grippers[name.replace(" ", "").casefold()]()
        except (AttributeError, KeyError) as error:
            raise ValueError(f"Unknown gripper: {name}") from error

    @staticmethod
    def _make_classifier(name):
        classifiers = {
            "svm": SVMClassifier,
            "logisticregression": LogisticRegressionClassifier,
            "neuralnetwork": NeuralNetworkClassifier,
        }
        try:
            return classifiers[name.replace(" ", "").casefold()]
        except (AttributeError, KeyError) as error:
            raise ValueError(f"Unknown classifier: {name}") from error

    @staticmethod
    def _make_object(name):
        objects = {"cube": Cube, "cylinder": Cylinder}
        try:
            return objects[name.casefold()]()
        except (AttributeError, KeyError) as error:
            raise ValueError(f"Unknown object: {name}") from error
