import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QProgressDialog

from controller.stub_controller import StubController
from view.app import GraspPlannerWindow


def test_gui_screens_call_controller_and_generate_reports(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())

    assert window.pages.currentWidget() is window.start_page
    window.show_login(register=True)
    window.login_page.username.setText("user")
    window.login_page.password.setText("pass")
    window.login_page._submit()
    assert window.pages.currentWidget() is window.main_page

    window.main_page._run_grasp()
    assert "success" in window.main_page.output.text()

    dataset_calls = []
    window.controller.generate_dataset = (
        lambda size, gripper, obj: dataset_calls.append((size, gripper, obj))
        or {"rows": size}
    )
    window.settings.dataset_size.setValue(8)
    window.main_page.gripper.setCurrentText("ThreeFingerGripper")
    window.main_page.object.setCurrentText("Cylinder")
    window.main_page._generate_dataset()
    assert dataset_calls == [(8, "ThreeFingerGripper", "Cylinder")]

    report_calls = []
    window.controller.generate_reports = (
        lambda output_dir: report_calls.append(output_dir)
        or {"source": "your saved grasps", "reports": []}
    )
    window.settings.output_dir.setText(str(tmp_path))
    window.main_page._generate_reports()
    assert report_calls == [str(tmp_path)]
    assert "your saved grasps" in window.main_page.output.text()

    window.show_settings()
    assert window.pages.currentWidget() is window.settings
    window.close()
    app.processEvents()


def test_my_grasps_displays_database_rows_in_columns():
    app = QApplication.instance() or QApplication([])
    controller = StubController()
    controller.my_grasps = lambda: [
        {
            "id": 7,
            "user_id": 2,
            "gripper": "three_finger_gripper",
            "object": "cylinder",
            "x": 0.1,
            "y": 0.2,
            "z": 0.3,
            "roll": 0.0,
            "pitch": 0.1,
            "yaw": 0.2,
            "success": 1,
            "shake_score": 0.85,
        }
    ]
    window = GraspPlannerWindow(controller)

    window.main_page._my_grasps()

    table = window.main_page.grasps_table
    assert table.rowCount() == 1
    assert table.columnCount() == 12
    assert table.item(0, 0).text() == "7"
    assert table.item(0, 2).text() == "three_finger_gripper"
    assert table.item(0, 10).text() == "Success"
    assert table.item(0, 11).text() == "0.85"
    window.close()
    app.processEvents()


def test_faq_page_can_be_opened_and_returns_to_previous_page():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())

    window.show_faq()
    assert window.pages.currentWidget() is window.faq_page
    assert any("dataset generation" in question.lower()
               for question, _ in window.faq_page.FAQ_ITEMS)
    window.faq_page.back_button.click()
    assert window.pages.currentWidget() is window.start_page

    window.show_main()
    window.show_faq()
    window.faq_page.back_button.click()
    assert window.pages.currentWidget() is window.main_page
    window.close()
    app.processEvents()


def test_about_page_can_be_opened_and_returns_to_previous_page():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())

    window.show_about()
    assert window.pages.currentWidget() is window.about_page
    window.about_page.back_button.click()
    assert window.pages.currentWidget() is window.start_page

    window.show_main()
    window.show_about()
    window.about_page.back_button.click()
    assert window.pages.currentWidget() is window.main_page
    window.close()
    app.processEvents()


def test_my_models_displays_database_rows_in_columns():
    app = QApplication.instance() or QApplication([])
    controller = StubController()
    controller.my_models = lambda: [
        {
            "id": 3,
            "user_id": 2,
            "accuracy": 0.75,
            "gripper": "three_finger_gripper",
            "object": "cube",
            "classifier": "LogisticRegressionClassifier",
            "path": "data/model.joblib",
        }
    ]
    window = GraspPlannerWindow(controller)

    window.main_page._my_models()

    table = window.main_page.grasps_table
    assert table.rowCount() == 1
    assert table.columnCount() == 6
    assert table.item(0, 0).text() == "3"
    assert table.item(0, 1).text() == "LogisticRegressionClassifier"
    assert table.item(0, 2).text() == "three_finger_gripper"
    assert table.item(0, 4).text() == "75.00%"
    assert table.item(0, 5).text() == "data/model.joblib"
    window.close()
    app.processEvents()


def test_train_model_passes_selected_classifier_to_controller():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())
    calls = []
    window.controller.train_model = (
        lambda classifier_name: calls.append(classifier_name) or 0.8
    )

    assert window.main_page.classifier.currentText() == "SVM"
    assert [
        window.main_page.classifier.itemText(index)
        for index in range(window.main_page.classifier.count())
    ] == ["SVM", "Logistic Regression", "Neural Network"]
    window.main_page.classifier.setCurrentText("Neural Network")
    window.main_page._train_model()

    assert calls == ["Neural Network"]
    assert "0.8" in window.main_page.output.text()
    window.close()
    app.processEvents()


def test_long_running_actions_show_a_wait_indicator():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())
    window.show()
    app.processEvents()
    observed = {}

    def generate_dataset(size, gripper, obj):
        wait = QApplication.activeModalWidget()
        observed["dialog"] = wait
        assert isinstance(wait, QProgressDialog)
        assert "Please wait" in wait.windowTitle()
        assert "balanced dataset" in wait.labelText()
        return {"rows": size}

    window.controller.generate_dataset = generate_dataset
    window.main_page._generate_dataset()

    assert observed["dialog"].isHidden()
    assert "Dataset generation" in window.main_page.output.text()
    assert "#111111" in window.main_page.output.styleSheet()
    window.close()
    app.processEvents()


def test_show_in_simulator_tick_box_is_passed_to_run_grasp():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())
    calls = []
    window.controller.run_grasp = (
        lambda gripper, obj, show: calls.append(show) or {"success": True}
    )

    window.main_page._run_grasp()
    window.main_page.show_sim.setChecked(True)
    window.main_page._run_grasp()

    assert calls == [False, True]
    window.close()
    app.processEvents()


def test_my_models_show_in_table_and_delete_selected_model():
    app = QApplication.instance() or QApplication([])
    window = GraspPlannerWindow(StubController())
    page = window.main_page
    deleted = []
    window.controller.delete_model = lambda model_id: deleted.append(model_id) or True

    page._my_models()
    assert page.grasps_table.item(0, 1).text() == "LogisticRegressionClassifier"
    page.grasps_table.selectRow(0)
    page._delete_selected()

    assert deleted == [1]
    window.close()
    app.processEvents()
