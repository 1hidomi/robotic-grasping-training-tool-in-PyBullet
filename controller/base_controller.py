from abc import ABC, abstractmethod
class BaseController(ABC):
  @abstractmethod
  def login(self, username, password):
    pass

  @abstractmethod
  def register(self, username, password):
    pass

  @abstractmethod
  def logout(self):
    pass

  @abstractmethod
  def run_grasp(self, gripper_name, object_name, show=False):
    pass

  @abstractmethod
  def generate_dataset(self, n, gripper_name="TwoFingerGripper", object_name="Cube"):
    pass

  @abstractmethod
  def train_model(self, classifier_name="SVM"):
    pass

  @abstractmethod
  def run_test(self, n):
    pass

  @abstractmethod
  def run_ga(self, gripper_name="TwoFingerGripper", object_name="Cube"):
    pass

  @abstractmethod
  def my_grasps(self):
    pass

  @abstractmethod
  def my_models(self):
    pass

  @abstractmethod
  def delete_grasp(self, grasp_id):
    pass

  @abstractmethod
  def delete_model(self, model_id):
    pass

  @abstractmethod
  def my_activity(self):
    pass

  @abstractmethod
  def generate_reports(self, output_dir):
    pass

  @abstractmethod
  def show_best_grasp(self):
    pass