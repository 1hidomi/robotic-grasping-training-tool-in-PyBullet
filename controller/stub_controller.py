from controller.base_controller import BaseController

class StubController(BaseController):
  def login(self, username, password):
    # stub
    return True

  def register(self, username, password):
    # stub
    return True

  def logout(self):
    # stub
    return True

  def run_grasp(self, gripper_name, object_name, show=False):
    # stub
    return {"success" : True, "pose": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "shake_score": 0.5}

  def generate_dataset(self, n, gripper_name="TwoFingerGripper", object_name="Cube"):
    # stub
    return 0.82

  def train_model(self, classifier_name="SVM"):
    # stub
    return 0.67

  def run_test(self, n):
    # stub
    return 0.75

  def run_ga(self, gripper_name="TwoFingerGripper", object_name="Cube"):
    # stub
    return {"best_poses": [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)], "best_score_per_gen": [1.0, 2.0]}

  def my_grasps(self):
    # stub
    return [{"gripper": "ThreeFinger", "object": "Cube", "success": True, "shake_score": 0.6}]

  def my_models(self):
    # stub
    return [{"id": 1, "path": "model.joblib", "accuracy": 0.75, "gripper": "ThreeFingerGripper", "object": "Cube", "classifier": "LogisticRegressionClassifier"}]

  def delete_grasp(self, grasp_id):
    # stub
    return True

  def delete_model(self, model_id):
    # stub
    return True

  def my_activity(self):
    # stub
    return [{"action": "trained SVMClassifier (accuracy 0.80)", "time": "2026-12-15 14:02:00"}]

  def generate_reports(self, output_dir):
    # stub
    return {"source": "stub data", "reports": []}

  def show_best_grasp(self):
    # stub
    return {"success": True, "pose": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}